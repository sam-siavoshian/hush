"""Homophene expansion: for the top guesses of each clip, add variants where ONE word is swapped for a common word that
looks the same on the lips (same sequence of viseme classes, from CMUdict pronunciations). The context LM then chooses.
Writes /home/user/data/ctx/homophene_<setup>.jsonl: {"i", "texts", "parent" (index in the n-best), "nswap"}."""
import sys, os, re, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordfreq import zipf_frequency
from eval.context_lib import D, load_nbest
ap = argparse.ArgumentParser(); ap.add_argument('--setup', default='single'); ap.add_argument('--parents', type=int, default=2)
ap.add_argument('--per_word', type=int, default=5); ap.add_argument('--min_zipf', type=float, default=3.8)
ap.add_argument('--analyze', action='store_true', help='also: how many top-1 word substitutions are look-alike pairs, and the oracle WER of the expanded list')
a = ap.parse_args() if __name__ == '__main__' else ap.parse_args([])
# phoneme -> viseme class (consonants after Jeffers & Barley / Lee & Yook; vowels by lip shape)
V = {}
for cls, ph in dict(P='P B M', F='F V', T='TH DH', D='T D N L', S='S Z', J='CH JH SH ZH', K='K G NG HH', R='R ER', W='W UW UH',
                    i='IY IH Y', e='EH EY AE', a='AA AH AY', o='AO OW OY', u='AW').items():
    for p in ph.split(): V[p] = cls
pron = collections.defaultdict(set); phon = collections.defaultdict(set)
for l in open(f'{D}/cmudict.dict'):
    p = l.split('#')[0].split()
    if len(p) < 2: continue
    w = re.sub(r'\(\d\)$', '', p[0]).upper()
    pron[w].add(''.join(V[re.sub(r'\d', '', x)] for x in p[1:])); phon[w].add(tuple(re.sub(r'\d', '', x) for x in p[1:]))
groups = collections.defaultdict(set)
for w, vs in pron.items():
    if zipf_frequency(w.lower(), 'en') >= a.min_zipf and re.fullmatch(r"[A-Z']+", w):
        for v in vs: groups[v].add(w)
def alts(w):
    c = set()
    for v in pron.get(w, ()): c |= groups[v]
    c.discard(w)
    return sorted(c, key=lambda x: -zipf_frequency(x.lower(), 'en'))[:a.per_word]
if __name__ == '__main__':
    nb = load_nbest(a.setup); out = open(f'{D}/homophene_{a.setup}.jsonl', 'w'); n = 0; fix = 0
    for i, x in sorted(nb.items()):
        have = {h['text'] for h in x['nbest']}; T, P = [], []
        for pi, h in enumerate(x['nbest'][:a.parents]):
            ws = h['text'].split()
            for j, w in enumerate(ws):
                for alt in alts(w):
                    t = ' '.join(ws[:j] + [alt] + ws[j + 1:])
                    if t not in have: have.add(t); T.append(t); P.append(pi)
        out.write(json.dumps(dict(i=i, texts=T, parent=P, nswap=[1] * len(T))) + '\n'); n += len(T); fix += x['ref'] in T
    print('clips', len(nb), 'variants per clip', round(n / len(nb), 1), '; clips whose exact reference is a new variant:', fix)
    for w in ('MAD', 'BAT', 'FINE', 'TIME', 'TEN', 'HUMILITY', 'CHECK', 'PRICE', 'WRITE'): print(w, '->', alts(w))
    out.close()
    if a.analyze:
        import jiwer
        def led(p, q):
            d = list(range(len(q) + 1))
            for i in range(1, len(p) + 1):
                pr, d[0] = d[0], i
                for j in range(1, len(q) + 1): pr, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, pr + (p[i - 1] != q[j - 1]))
            return d[-1]
        near = collections.Counter(); pd = collections.Counter()
        sub = collections.Counter(); tot = collections.Counter(); ex = []; N = o10 = ox = 0; X = [json.loads(l) for l in open(f'{D}/homophene_{a.setup}.jsonl')]
        for x, e in zip([nb[i] for i in sorted(nb)], X):
            r = x['ref'].split(); N += len(r)
            if not x['nbest']: o10 += len(r); ox += len(r); continue
            al = jiwer.process_words(x['ref'], x['nbest'][0]['text']); h = x['nbest'][0]['text'].split()
            for c in al.alignments[0]:
                tot[c.type] += max(c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx)
                if c.type == 'substitute':
                    for u, v in zip(r[c.ref_start_idx:c.ref_end_idx], h[c.hyp_start_idx:c.hyp_end_idx]):
                        same = bool(pron.get(u, set()) & pron.get(v, set())); sub[same] += 1
                        if u in pron and v in pron:
                            d = min(led(p, q) / max(len(p), len(q)) for p in pron[u] for q in pron[v]); near[d <= 0.34] += 1; pd[len(pron) and min(led(p, q) / max(len(p), len(q)) for p in phon[u] for q in phon[v]) <= 0.34] += 1
                        if same and len(ex) < 20: ex.append(f'{u}->{v}')
            W = lambda t: jiwer.process_words(x['ref'], t); E = lambda t: (lambda o: o.substitutions + o.deletions + o.insertions)(W(t))
            b = min(E(hh['text']) for hh in x['nbest']); o10 += b; ox += min([b] + [E(t) for t in e['texts']])
        print('top-1 word errors by type:', dict(tot)); print(f'substituted word pairs with identical viseme sequence: {sub[True]} of {sub[True] + sub[False]}', ex)
        print(f'pairs within 1/3 edit distance in visemes: {near[True]} of {near[True] + near[False]};  within 1/3 edit distance in phonemes (sound-alike, would also be heard wrong): {pd[True]}')
        print(f'oracle WER top-10 {100 * o10 / N:.2f}%  ->  with homophene variants {100 * ox / N:.2f}%')
