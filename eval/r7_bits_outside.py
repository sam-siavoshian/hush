"""The outside language models of the common yardstick (docs/research/r7_bits.md, part C): the list of words to choose from, and how likely each is.

  python eval/r7_bits_outside.py LISTS.json        # dev part; needs about 6 GB of memory and downloads Qwen2.5-0.5B and -1.5B (Apache-2.0) once
LISTS holds words said, so it stays outside git. Every system must use the same file."""
import json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
SIZE = 100
SHORT = "'s 're 've 'll 'm 'd 't".split()
STEMS = set("it that he she there what who let here where how i you we they don didn doesn can won isn aren wasn weren couldn wouldn shouldn haven hasn hadn ain".split())


class Outside:
    def __init__(self, name, threads=2):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from wordfreq import zipf_frequency
        torch.set_num_threads(threads); self.torch = torch; self.tok = AutoTokenizer.from_pretrained(name); self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()
        V = self.lm.config.vocab_size; piece = self.tok.convert_ids_to_tokens(list(range(len(self.tok)))); self.words, self.index = [], {}
        self.spaced, self.bare = np.full(V, -1), np.full(V, -1)            # piece -> word, inside a sentence and at its start
        for i, p in enumerate(piece):
            if p is None: continue
            m = re.fullmatch('(\u0120?)([A-Za-z]+)', p)
            if not m or zipf_frequency(m[2].lower(), 'en') < 3 and m[2].lower() not in STEMS: continue
            w = m[2].lower()
            if w not in self.index: self.index[w] = len(self.words); self.words.append(w)
            (self.spaced if m[1] else self.bare)[i] = self.index[w]
        self.starts = np.array([bool(p) and p[0] == '\u0120' and len(p) > 1 and p[1].isalpha() for p in piece] + [False] * (V - len(piece)))      # any word inside a sentence
        self.first = np.array([bool(p) and p[0].isalpha() and p[0] != '\u0120' for p in piece] + [False] * (V - len(piece)))
        self.short = {s: self.tok.encode(s, add_special_tokens=False) for s in SHORT}; assert all(len(v) == 1 for v in self.short.values()), self.short

    def sentence(self, words):
        """words: lower case, true sentence -> per place {word: log p} over all one-piece words and short forms."""
        from hush.llm import to_sentence_case
        torch, tok = self.torch, self.tok; bos = tok.eos_token_id; n = len(words); text = to_sentence_case(' '.join(words)).split(); assert len(text) == n
        ids, place = [bos], []                      # place[i]: where the prediction of word i is read
        for i, w in enumerate(text): place.append(len(ids) - 1); ids += tok.encode((' ' if i else '') + w, add_special_tokens=False)
        with torch.no_grad(): lp = self.lm(input_ids=torch.tensor([ids])).logits[0, place].float().log_softmax(-1).numpy().astype(np.float64)
        out, ask = [], []
        for i in range(n):
            ok, to = (self.starts, self.spaced) if i else (self.first, self.bare); p = np.exp(lp[i]) * ok[:lp.shape[1]]; total = p.sum(); q = np.zeros(len(self.words)); m = to >= 0; np.add.at(q, to[m], p[m]); q /= total; out.append(q)
            ask += [(i, w) for w in STEMS if w in self.index and q[self.index[w]] > 1e-5]
        rows = []
        for i, w in ask:
            t = (w if i else w[0].upper() + w[1:]); t = 'I' if w == 'i' else t; rows.append(ids[:place[i] + 1] + tok.encode((' ' if i else '') + t, add_special_tokens=False))
        forms = [{} for _ in range(n)]
        order = sorted(range(len(rows)), key=lambda r: len(rows[r]))
        for a in range(0, len(order), 24):
            part = order[a:a + 24]; L = max(len(rows[r]) for r in part); x = torch.tensor([rows[r] + [bos] * (L - len(rows[r])) for r in part])
            with torch.no_grad(): h = self.lm.model(input_ids=x).last_hidden_state[torch.arange(len(part)), torch.tensor([len(rows[r]) - 1 for r in part])]; e = self.lm.lm_head(h).float().softmax(-1).numpy()
            for r, e_ in zip(part, e): i, w = ask[r]; forms[i][w] = {s: float(e_[self.short[s][0]]) for s in SHORT}
        res = []
        for q, f in zip(out, forms):
            d = dict(zip(self.words, q.tolist()))
            for w, s in f.items():
                p = d[w]; d[w] = p * max(1e-6, 1 - sum(s.values()))
                for k, v in s.items(): d[w + k] = p * v
            res.append(d)
        return res


def main(out):
    from eval.openbench import load
    from wordfreq import word_frequency
    C = load('dev', crops=False); big = Outside('Qwen/Qwen2.5-1.5B'); res = {}; t0 = time.time(); inside = total = 0
    for k, c in enumerate(C):
        w = c['text'].lower().split(); D = big.sentence(w); L = []
        for i, d in enumerate(D):
            top = sorted(d, key=lambda x: (-d[x], x))[:SIZE]; L.append(dict(words=top, big=[math.log(d[x] + 1e-12) for x in top], zipf=[math.log(word_frequency(x, 'en') + 1e-9) for x in top])); inside += w[i] in top; total += 1
        res[c['id']] = dict(true=w, places=L)
        if k % 50 == 0: print(k, f'{(time.time() - t0) / (k + 1):.1f} s each', flush=True)
    print(f'true word in the list: {inside} of {total}', flush=True); del big; small = Outside('Qwen/Qwen2.5-0.5B')
    for r in res.values():
        for p, d in zip(r['places'], small.sentence(r['true'])): p['small'] = [math.log(d.get(x, 0) + 1e-12) for x in p['words']]
    for m in ('zipf', 'small', 'big'):
        v = [p[m][p['words'].index(w)] if w in p['words'] else math.log(max(1e-6, 1 - sum(map(math.exp, p[m])))) for r in res.values() for w, p in zip(r['true'], r['places'])]; print(f'{m}: {-np.mean(v) / math.log(2):.2f} bits a word, unfitted')
    json.dump(res, open(out, 'w')); print('OUTSIDEDONE')


if __name__ == '__main__': main(sys.argv[1])
