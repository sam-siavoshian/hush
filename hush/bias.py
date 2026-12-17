"""Personal vocabulary: nudge the beam search toward words the user says often (names, jargon, rare words).

A prefix tree over the words' sub-word tokens. A hypothesis earns `weight` per token while it is spelling one of
the words; if it abandons the word half-way it gives the bonus back, so only whole words are favored. The bonus
only re-orders candidates the lip-reading model already considers; it cannot invent words the lips do not fit.

Measured on 200 hard LRS3 sentences (eval/vocab_bias.py), weight 1.0: rare words recognized 68.6% -> 78.1%, word error
rate unchanged (24.3% -> 24.4%); a list of 80 words none of which were said did no harm (23.9%). Weight 2 raised errors
to 27.4% and weight 3 made the decoder string listed words together (79%), hence the cap.
"""
MAX_WEIGHT = 1.5
import os, re
import torch
from espnet.nets.scorer_interface import BatchScorerInterface

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPM = os.path.join(ROOT, 'models', 'spm', 'unigram5000.model')
VOCAB_FILE = os.path.expanduser('~/.hush/vocabulary.txt')


def load_words(path=VOCAB_FILE):
    if not path or not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding='utf-8'):
        w = line.split('#')[0].strip()
        if w: out.append(w)
    return out


_sp = None


def rare_words(text, spm_path=SPM):
    """Words the model has to spell from 2+ sub-word pieces (names, jargon, uncommon words)."""
    global _sp
    import sentencepiece as spm
    from hush.adapt import normalize_text
    _sp = _sp or spm.SentencePieceProcessor(model_file=spm_path)
    return [w for w in dict.fromkeys(normalize_text(text).split()) if len(w) > 3 and len(_sp.encode(w)) >= 2]


def add_words(words, path=VOCAB_FILE, limit=500, source='learned', keep_case=False):
    """Append new words to the vocabulary file; returns the ones added. keep_case: store them as written (for words
    the user typed, e.g. DB or OAuth); learned words are stored lower-case so they don't change how text is cased."""
    have = {w.upper() for w in load_words(path)}
    new = [w for w in words if w.upper() not in have][:max(0, limit - len(have))]
    if new:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fresh = not os.path.exists(path)
        with open(path, 'a', encoding='utf-8') as f:
            if fresh:
                f.write('# Words Hush should favor: names, jargon, rare words. One per line; phrases are fine.\n')
            f.write(''.join((w if keep_case else w.lower()) + f'  # {source}\n' for w in new))
    return new


PACK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vocab_packs')


def pack_words(name):
    """Words of a built-in vocabulary pack (hush/vocab_packs/<name>.txt), or [] if there is none."""
    return load_words(os.path.join(PACK_DIR, os.path.basename(name) + '.txt'))


def vocab_pack_names():
    return sorted(f[:-4] for f in os.listdir(PACK_DIR) if f.endswith('.txt')) if os.path.isdir(PACK_DIR) else []


# The model writes acronyms as one word (its training text has DNA, CEO, TV). Hush lower-cases its output, so these
# get their capitals back. Not IT or US, which are usually the words "it" and "us".
ACRONYMS = ('API AWS CEO CIA CPU CSS DB DNA ETA FAQ FBI GPU HIV HTML HTTP JSON KPI LGTM MIT MVP NASA OKR PDF PR '
            'SQL SSO TV UI UK UN URL USA UX VPN YAML AI ASAP CI GPS OK').split()


def written_forms(words):
    """{normalized phrase: written form} for vocabulary entries with capitals, plus common acronyms."""
    from hush.adapt import normalize_text
    forms = {a: a for a in ACRONYMS}
    for w in words:
        if any(c.isupper() for c in w):
            forms[normalize_text(w)] = w.strip()
    return forms


def apply_casing(text, forms):
    """Give vocabulary words and acronyms their written form in sentence-cased text: 'the db' -> 'the DB'."""
    if not forms or not text:
        return text
    pattern = getattr(apply_casing, '_cache', {}).get(id(forms))
    if pattern is None or pattern[0] is not forms:
        keys = sorted(forms, key=len, reverse=True)  # longest first: "API key" before "API"
        rx = re.compile(r"(?<![\w'])(" + '|'.join(re.escape(k).replace(r'\ ', r'\s+') for k in keys) + r")(?![\w'])", re.I)
        pattern = (forms, rx, {k.upper(): v for k, v in forms.items()})
        apply_casing._cache = {id(forms): pattern}
    _, rx, up = pattern
    return rx.sub(lambda m: up.get(re.sub(r'\s+', ' ', m.group(0).upper()), m.group(0)), text)


class VocabularyBias(BatchScorerInterface):
    def __init__(self, words, token_list, weight=1.0, spm_path=SPM):
        import sentencepiece as spm
        from hush.adapt import normalize_text
        sp = spm.SentencePieceProcessor(model_file=spm_path)
        idx = {t: i for i, t in enumerate(token_list)}
        self.n, self.w, self.eos = len(token_list), min(float(weight), MAX_WEIGHT), len(token_list) - 1
        self.children, self.terminal = [{}], set()
        self.words = []
        for word in words:
            text = normalize_text(word)
            ids = [idx.get(p) for p in sp.encode(text, out_type=str)] if text else []
            if not ids or None in ids:
                continue
            node = 0
            for t in ids:
                if t not in self.children[node]:
                    self.children[node][t] = len(self.children); self.children.append({})
                node = self.children[node][t]
            self.terminal.add(node); self.words.append(text)
        self.word_start = torch.tensor([t.startswith('▁') for t in token_list])
        self.word_start[self.eos] = True
        roots = list(self.children[0])
        self.root_ids = torch.tensor(roots, dtype=torch.long) if roots else torch.zeros(0, dtype=torch.long)

    def __len__(self):
        return len(self.words)

    def init_state(self, x):
        return None

    def _step(self, state, tok):
        node, depth = state
        if tok in self.children[node]:
            return self.children[node][tok], depth + 1
        if tok in self.children[0] and (depth == 0 or self.word_start[tok]):
            return self.children[0][tok], 1
        return 0, 0

    def _scores(self, state):
        node, depth = state
        s = torch.zeros(self.n)
        if depth > 0:
            s.fill_(-self.w * depth)  # leaving the word half-way: give the bonus back
            if node in self.terminal:
                s[self.word_start] = 0.0  # a whole word was spelled: keep it
        if len(self.root_ids):
            s[self.root_ids] = s[self.root_ids] + self.w
        for t in self.children[node]:
            s[t] = self.w
        return s

    def score(self, y, state, x):
        st = (0, 0) if state is None or len(y) <= 1 else self._step(state, int(y[-1]))
        return self._scores(st), st

    def batch_score(self, ys, states, xs):
        out_s, out_st = [], []
        for y, st in zip(ys, states):
            st = (0, 0) if st is None or len(y) <= 1 else self._step(st, int(y[-1]))
            out_s.append(self._scores(st)); out_st.append(st)
        return torch.stack(out_s).to(xs.dtype), out_st

    def select_state(self, state, i, new_id=None):
        return None if state is None else state[i]
