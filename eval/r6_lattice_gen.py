"""Build new sentences for a split and score them exactly with the beam's own score (eval/r6_lattice_words.py). Resumable.
    lane.sh short .venv/bin/python eval/r6_lattice_gen.py --split A
Writes OUT/gen_<tag>_<split>.pkl: per clip every scored sentence (text, words as pieces, per-piece scores, how it was made)."""
import sys, os, time, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.r6_lattice_lib import OUT, Data, scorer
from eval.r6_lattice_words import Builder, load_lookalikes
ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--limit', type=int, default=999)
ap.add_argument('--tag', default='base'); ap.add_argument('--budget', type=float, default=660, help='stop after this many seconds (resume later)')
ap.add_argument('--start', type=int, default=80); ap.add_argument('--per_round', type=int, default=48); ap.add_argument('--bases', type=int, default=3); ap.add_argument('--rounds', type=int, default=4)
ap.add_argument('--no_look', action='store_true')
a = ap.parse_args(); torch.set_num_threads(a.threads); T0 = time.time()
path = f'{OUT}/gen_{a.tag}_{a.split}.pkl'; done = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
D = Data(a.split); sc = scorer(); look = None if a.no_look else load_lookalikes('/home/user/data/ctx/cmudict.dict')
units = sc.rec.token_list; starts = [u.startswith('▁') for u in units]
text = lambda w: ''.join(units[t] for t in w).replace('▁', '')
B = Builder(sc, starts, lambda w: tuple(D.encode(w)), text, look, per_round=a.per_round, bases=a.bases, rounds=a.rounds)
def save(): pickle.dump(done, open(path + '.tmp', 'wb')); os.replace(path + '.tmp', path)
for c in D.clips[:a.limit]:
    if c['i'] in done: continue
    if time.time() - T0 > a.budget: break
    t = time.time(); sc.set_input(D.enc(c['i'])); B.start([h['toks'] for h in c['hyps'][:a.start]]); t1 = time.time(); n0 = len(B.pool)
    pool = B.run()
    done[c['i']] = dict(pool=[dict(text=e['text'], words=e['words'], s=e['s'], how=e['how'], total=e['total']) for e in pool], sec=(round(t1 - t, 2), round(time.time() - t1, 2)), n0=n0, trace=B.trace)
    if len(done) % 10 == 0: save(); print(len(done), done[c['i']]['sec'], n0, len(pool), B.trace, '|', c['ref'], '|', c['hyps'][0]['text'], '|', pool[0]['text'], pool[0]['how'], flush=True)
save(); print('done', len(done), 'of', len(D.clips))
