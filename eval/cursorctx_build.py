"""Build the context of every arm for every LRS3 test clip -> /home/user/data/cursorctx/contexts[_pass2].json
  {"<clip>": {"<arm>": "<context text>"}}.   Arms (all end just before the clip; the re-ranker reads the last 100 words):
    b     true text of the talk, as the transcript has it (the arm the README's numbers come from)
    bh    the same words as Hush would have typed them: utterances of <= 12 words, sentence case, full stops, no commas
    c0-2  bh with the errors of real Hush decodes transplanted (three random draws; eval/cursorctx_lib.py)
    d0-2  c with the words Hush flagged put right, and sentences it would have held back as unsure right as a whole
    x     true text of another talk (a stale history: the user moved to another document)
    n25   b with 25% of the words replaced at random (the README's earlier noisy-context arm, same code)
    rT/rS the earlier LRS3 test clips of the same talk, true / as Hush read them (real output, but not adjacent text)
  --pass2 scores.json: arm c+ = c0 where the donors' first guess is the one context re-ranking picked for them in
    pass 1 (arm c0), as the app would have produced them."""
import sys, os, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.cursorctx_lib import *
from wordfreq import top_n_list
ap = argparse.ArgumentParser(); ap.add_argument('--pass2', default=''); a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
meta = json.load(open(META)); clips = {s: load(s) for s in 'ABC'}; by_i = {c.i: c for s in clips for c in clips[s]}
picked = json.load(open(a.pass2)) if a.pass2 else None

def donors_for(split):
    d = collections.defaultdict(list)
    for s in 'ABC':
        if s == split: continue
        for c in clips[s]:
            if not c.ref: continue
            hyp = picked[str(c.i)]['c0'].split() if picked and 'c0' in picked.get(str(c.i), {}) else None
            d[len(c.ref)].append(Donor(c, hyp))
    return d
D = {s: donors_for(s) for s in 'ABC'}
vocab = top_n_list('en', 3000)
ted = [m for m in meta if m['ted']]
out = {}; stats = collections.Counter()
for m in meta:
    i = m['i']; s = SPLIT_OF(i); c = {}
    if m['ted']:
        utts = utterances(clean_ctx(m['ted']['w300']))
        if picked:
            own, _, e, n = simulate(utts, D[s], 1000 * i); c['c+'] = hush_text(own); stats['e+' + s] += e; stats['n+' + s] += n
        else:
            c['b'] = clean_ctx(m['ted']['w100']); c['bh'] = hush_text(utts)
            for k in range(3):
                own, fixed, e, n = simulate(utts, D[s], 1000 * i + k)
                c[f'c{k}'] = hush_text(own); c[f'd{k}'] = hush_text(fixed)
                stats['e' + s] += e; stats['n' + s] += n; stats['ef' + s] += sum(edits(f, u) for f, u in zip(fixed, utts))
                # how wrong is the part the re-ranker reads (the last 100 words)?
            other = [o for o in ted if o['talk'] != m['talk'] and SPLIT_OF(o['i']) == s]
            c['x'] = clean_ctx(other[(i * 7919) % len(other)]['ted']['w100'])
            c['n25'] = corrupt(clean_ctx(m['ted']['w100']), 0.25, i, vocab)
    if not picked:
        prev = [j for j in m['snip_clips'] if j in by_i]
        if prev:
            c['rT'] = hush_text([by_i[j].ref for j in prev]); c['rS'] = hush_text([by_i[j].texts[0] for j in prev])
    out[str(i)] = c
json.dump(out, open(f'{OUT}/contexts{"_pass2" if picked else ""}.json', 'w'))
print('clips', len(out), 'with transcript', sum('b' in c or 'c+' in c for c in out.values()), 'with earlier test clips', sum('rT' in c for c in out.values()))
for s in 'ABC':
    if picked: print(f'split {s}: simulated own-output context (re-ranked donors), word errors {100 * stats["e+" + s] / max(1, stats["n+" + s]):.1f}%')
    else: print(f'split {s}: simulated own-output context, word errors {100 * stats["e" + s] / stats["n" + s]:.1f}%; after fixing what was flagged {100 * stats["ef" + s] / stats["n" + s]:.1f}%')
if not picked:
    for i in ('300', '301'):
        for k in ('b', 'bh', 'c0', 'd0', 'x', 'n25', 'rS'): print(i, k, '|', out[i].get(k, '')[-260:])
