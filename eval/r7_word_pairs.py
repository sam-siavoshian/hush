"""Round 7: how many words of fluent speech could test voicing on the lips? Counts words that become ANOTHER common word when only the voicing of one stop changes (bill/pill, down/town, feed/feet). Reads texts, prints counts only.
  PYTHONPATH=<folder with cmudict and wordfreq> python eval/r7_word_pairs.py dev.jsonl [least Zipf frequency of the partner, 3.5]
"""
import collections, json, re, sys
import cmudict
from wordfreq import zipf_frequency as zipf
SWAP = dict(B='P', P='B', D='T', T='D', G='K', K='G'); LIPS = {'B': 'lips', 'P': 'lips', 'D': 'tongue tip', 'T': 'tongue tip', 'G': 'tongue back', 'K': 'tongue back'}
SMALL = set('to do a an and at but it that had did would could should what not get got be by been because can just out about good as is the of in on for or if so you your i we he she they them this there then than'.split())
D = {w: [tuple(re.sub(r'\d', '', p) for p in q) for q in v] for w, v in cmudict.dict().items() if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", w)}
BY = collections.defaultdict(list)
for w, v in D.items():
    for q in v[:1]: BY[q].append(w)
def partner(w, least):
    """{'start': (sound, word), 'end': (sound, word)}: the commonest partner, if common enough"""
    out = {}; q = D[w][0]
    for where, i in (('start', 0), ('end', len(q) - 1)):
        if q[i] in SWAP and len(q) > 1:
            c = [x for x in BY[q[:i] + (SWAP[q[i]],) + q[i + 1:]] if x != w and x not in D[w]]
            c = max(c, key=lambda x: zipf(x, 'en'), default=None)
            if c and zipf(c, 'en') >= least and "'" not in c: out[where] = (q[i], c)
    return out
if __name__ == '__main__':
    R = [json.loads(l) for l in open(sys.argv[1])]; least = float(sys.argv[2]) if len(sys.argv) > 2 else 3.5; n = 0; C = collections.defaultdict(list)
    for r in R:
        for w in r['text'].lower().split():
            n += 1; w = w.strip(".,?!'")
            if w not in D: continue
            for where, (s, c) in partner(w, least).items(): C[where, 'small' if w in SMALL or c in SMALL else 'full'].append((r['speaker'], r.get('kind', ''), s, w))
    print(f'{len(R)} sentences, {n} words, {len({r["speaker"] for r in R})} speakers; partner at least Zipf {least}')
    for (where, size), v in sorted(C.items()):
        k = collections.Counter(LIPS[s] for _, _, s, _ in v); voiced = sum(s in 'BDG' for _, _, s, _ in v); both = collections.defaultdict(set)
        for p, _, s, _ in v: both[p].add(s in 'BDG')
        print(f"{where:5} {size:5}: {len(v):4} words ({len({w for *_, w in v})} different), {len({p for p, *_ in v})} speakers, {sum(len(b) == 2 for b in both.values())} with both kinds; voiced {voiced}, voiceless {len(v) - voiced}; {dict(k)}; webcam {sum(x == 'webcam' for _, x, _, _ in v)}")
