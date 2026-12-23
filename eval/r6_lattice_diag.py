"""Quick search-or-model diagnosis: score the truth next to the beam's list, exactly, under the beam's own score.
    lane.sh short .venv/bin/python eval/r6_lattice_diag.py --split A
Writes OUT/diag_<split>.pkl: per clip the beam list's top 40 and the reference with per-piece scores."""
import sys, os, json, time, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.r6_lattice_lib import OUT, Data, scorer
ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--limit', type=int, default=999)
a = ap.parse_args(); torch.set_num_threads(a.threads)
path = f'{OUT}/diag_{a.split}.pkl'; done = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
D = Data(a.split); sc = scorer(); n = 0; t0 = time.time()
for c in D.clips[:a.limit]:
    if c['i'] in done: continue
    sc.set_input(D.enc(c['i']))
    toks = [h['toks'] for h in c['hyps'][:40]] + [D.encode(c['ref'])]
    t = time.time(); s = sc.score(toks); dt = time.time() - t
    done[c['i']] = dict(texts=[h['text'] for h in c['hyps'][:40]] + [c['ref']], s=s, sec=dt, L=max(map(len, toks))); n += len(toks)
    if len(done) % 20 == 0:
        pickle.dump(done, open(path + '.tmp', 'wb')); os.replace(path + '.tmp', path); print(len(done), round((time.time() - t0) / n * 1000, 1), 'ms per sentence scored', flush=True)
pickle.dump(done, open(path, 'wb'))
