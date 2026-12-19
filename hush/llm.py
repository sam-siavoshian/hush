"""Language-model post-processing of the lip-reading n-best list.

Two local, free options:
  * NBestRescorer: re-ranks the lip-reader's top guesses with a small causal LM (Hugging Face transformers),
    using what you wrote just before as context. It can only pick among candidates the lip-reader produced,
    so it never invents content.
  * OllamaCorrector: asks a local Ollama model to pick/merge candidates, using recent context. Optional.
"""
import json, re, urllib.request
import numpy as np


def _clean(t):
    return re.sub(r'\s+', ' ', t).strip()


def to_sentence_case(t):
    t = re.sub(r"\bto morrow\b", "tomorrow", _clean(t).lower())  # LRS3 training transcripts split this word
    if not t:
        return t
    t = re.sub(r"\bi\b", "I", t)
    t = re.sub(r"\bi'(m|ll|ve|d)\b", lambda m: "I'" + m.group(1), t)
    t = re.sub(r"([.?!] +)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)  # pieces of a long take
    return t[0].upper() + t[1:]


class NBestRescorer:
    """Re-ranks the lip-reader's top guesses with what you wrote just before.

    final = vsr_score + w_ctx * logP(guess | last ~100 words) + w_plain * logP(guess)
    The second term is negative: it removes the language model's general taste for short, common sentences,
    so what counts is how much the context raises a guess. Without context it changes nothing: plain LM
    re-ranking measured worse than none (eval/context_rescore.log, section 5: +0.8 points; with 100 words of
    true context and these weights: -1.9 points, 20.8% -> 18.9% of words wrong, better in both test halves).
    """
    CONTEXT_WORDS = 100
    TOP = 10

    def __init__(self, model_name='Qwen/Qwen2.5-0.5B', w_ctx=0.7, w_plain=-0.5, device='cpu', dtype=None, verbose=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()  # no API deprecation notices in the user's terminal
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.lm = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, low_cpu_mem_usage=True).to(device).eval()
        self.device, self.w_ctx, self.w_plain = device, w_ctx, w_plain
        self.bos = self.tok.bos_token or self.tok.eos_token or ''
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self._primed = None  # (context, cache, first-token log-probs): the context is read once, ahead of time
        self.dtype = dtype or self._pick_dtype(verbose)
        if self.dtype != torch.float32:
            self.lm = self.lm.to(self.dtype)

    def _pick_dtype(self, verbose):
        """bfloat16 halves memory and is ~3x faster on CPUs with bf16 units; on others it is slower. Measure."""
        import time
        torch = self.torch
        if self.device != 'cpu':
            return torch.float32
        x = torch.randint(100, 5000, (10, 40))
        times = {}
        for dt in (torch.float32, torch.bfloat16):
            try:
                m = self.lm.to(dt)
                with torch.no_grad():
                    m(input_ids=x[:2, :8])
                    t0 = time.perf_counter(); m(input_ids=x); times[dt] = time.perf_counter() - t0
            except Exception:
                pass
        self.lm = self.lm.to(torch.float32)
        best = min(times, key=times.get)
        if verbose:
            print(f'Context re-ranking: {"bfloat16" if best == torch.bfloat16 else "float32"} '
                  f'({1000 * times[best]:.0f} ms per 10 guesses)', flush=True)
        return best

    @staticmethod
    def last_words(text, n=None):
        w = _clean(text).split()
        return ' '.join(w[-(n or NBestRescorer.CONTEXT_WORDS):])

    def _read(self, context):
        torch = self.torch
        ids = self.tok(self.bos + context, add_special_tokens=False)['input_ids']
        with torch.no_grad():
            o = self.lm(input_ids=torch.tensor([ids], device=self.device), use_cache=True)
        return context, o.past_key_values, torch.log_softmax(o.logits[0, -1].float(), -1), len(ids)

    def prime(self, context):
        """Read the context now (e.g. right after a sentence is typed), so the next re-ranking only scores guesses."""
        context = self.last_words(context)
        if context and (self._primed is None or self._primed[0] != context):
            self._primed = self._read(context)

    def logprobs(self, sentences, context=''):
        """log P(sentence | context) for each sentence (sentence-cased, with a full stop), in one batch."""
        import copy
        torch = self.torch
        context = self.last_words(context) if context else ''
        if self._primed is not None and self._primed[0] == context:
            _, past, first, n_ctx = self._primed
            past = copy.deepcopy(past)  # the batch step below grows the cache in place
        else:
            _, past, first, n_ctx = self._read(context)
        s_ids = [self.tok((' ' if context else '') + to_sentence_case(s) + '.', add_special_tokens=False)['input_ids']
                 for s in sentences]
        B, L = len(s_ids), max(map(len, s_ids))
        x = torch.tensor([s + [self.pad] * (L - len(s)) for s in s_ids], device=self.device)
        m = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in s_ids], device=self.device)
        past.batch_repeat_interleave(B)
        am = torch.cat([torch.ones(B, n_ctx, dtype=torch.long, device=self.device), m], 1)
        with torch.no_grad():
            lg = self.lm(input_ids=x, attention_mask=am, past_key_values=past).logits
        lp = torch.log_softmax(lg[:, :-1].float(), -1).gather(2, x[:, 1:, None])[..., 0] * m[:, 1:]
        return np.array([float(first[s[0]] + lp[b].sum()) for b, s in enumerate(s_ids)])

    def rerank(self, nbest, context=''):
        context = self.last_words(context) if context else ''
        if len(nbest) <= 1 or not context:
            return nbest  # nothing to go on: the lip-reader's own order is better than the LM's taste
        top, rest = nbest[:self.TOP], nbest[self.TOP:]
        texts = [h['text'] for h in top]
        with_ctx, plain = self.logprobs(texts, context), self.logprobs(texts)
        for h, a, b in zip(top, with_ctx, plain):
            h['llm'] = float(a); h['final'] = h['score'] + self.w_ctx * float(a) + self.w_plain * float(b)
        return sorted(top, key=lambda h: -h['final']) + rest


class OllamaCorrector:
    SYSTEM = ("You fix the output of a silent lip-reading system. You get numbered candidate transcriptions of ONE "
              "utterance, best first. Lip-reading confuses look-alike sounds (p/b/m, f/v, t/d/n, k/g, s/z, ch/j/sh). "
              "Pick the candidate that is most plausible English, or combine words from candidates. Only change a word "
              "if a candidate or a look-alike sound supports it. Do not add new content. Use the recent context to "
              "resolve ambiguity. Return proper casing and punctuation.")

    def __init__(self, model='qwen3:4b', host='http://localhost:11434', timeout=30):
        self.model, self.host, self.timeout = model, host, timeout

    def available(self):
        try:
            urllib.request.urlopen(self.host + '/api/tags', timeout=1); return True
        except Exception:
            return False

    def correct(self, nbest, context=''):
        """Returns corrected text, or the top candidate if the LLM output is unusable.
        The JSON schema has a short 'notes' field first: thinking-style models put their reasoning there
        instead of leaking it into the answer."""
        fallback = to_sentence_case(nbest[0]['text']) if nbest else ''
        cands = '\n'.join(f'{i + 1}. {h["text"]}' for i, h in enumerate(nbest[:8]))
        user = (f'Recent context: "{context[-400:]}"\n\n' if context else '') + f'Candidates:\n{cands}'
        schema = {'type': 'object', 'properties': {'notes': {'type': 'string'}, 'text': {'type': 'string'}}, 'required': ['notes', 'text']}
        body = dict(model=self.model, stream=False, think=False, format=schema, options=dict(temperature=0, num_predict=400),
                    messages=[{'role': 'system', 'content': self.SYSTEM + " Keep 'notes' under 40 words; put only the final sentence in 'text'."},
                              {'role': 'user', 'content': user}])
        req = urllib.request.Request(self.host + '/api/chat', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                text = _clean(json.loads(json.loads(r.read())['message']['content'])['text'])
        except Exception:
            return fallback
        n_in = len(nbest[0]['text'].split()) if nbest else 0
        if not text or len(text.split()) > 2 * n_in + 4:
            return fallback
        return text
