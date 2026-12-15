"""Language-model post-processing of the lip-reading n-best list.

Two local, free options:
  * NBestRescorer: scores each candidate sentence with a small causal LM (Hugging Face transformers) and
    re-ranks: final = vsr_score + alpha * lm_logprob + beta * n_words. It can only pick among candidates the
    lip-reader produced, so it never invents content.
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
    def __init__(self, model_name='Qwen/Qwen2.5-1.5B', alpha=0.5, beta=0.0, device='cpu'):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(device).eval()
        self.device, self.alpha, self.beta = device, alpha, beta
        self.bos = self.tok.bos_token or self.tok.eos_token or ''

    def logprobs(self, sentences, context=''):
        """Total log-probability of each sentence (sentence-cased) given optional preceding context."""
        torch = self.torch
        prefix = (context.strip() + ' ') if context else ''
        ctx_ids = self.tok(self.bos + prefix, add_special_tokens=False)['input_ids'] if (self.bos or prefix) else []
        out = []
        for s in sentences:
            s_ids = self.tok(to_sentence_case(s) + '.', add_special_tokens=False)['input_ids']
            ids = torch.tensor([ctx_ids + s_ids], device=self.device)
            with torch.no_grad():
                logits = self.lm(ids).logits[0, :-1].float()
            lp = torch.log_softmax(logits, -1)
            tgt = ids[0, 1:]
            tok_lp = lp.gather(1, tgt[:, None])[:, 0]
            out.append(float(tok_lp[max(len(ctx_ids) - 1, 0):].sum()))
        return np.array(out)

    def rerank(self, nbest, context='', alpha=None, beta=None):
        alpha = self.alpha if alpha is None else alpha; beta = self.beta if beta is None else beta
        if len(nbest) <= 1:
            return nbest
        lps = self.logprobs([h['text'] for h in nbest], context)
        for h, lp in zip(nbest, lps):
            h['llm'] = float(lp)
            h['final'] = h['score'] + alpha * lp + beta * len(h['text'].split())
        return sorted(nbest, key=lambda h: -h['final'])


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
