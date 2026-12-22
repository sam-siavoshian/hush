"""Cost of the personal language model.
  default: the mixing step alone (no models loaded) - microseconds per beam-search step for 20 hypotheses, for
           personal texts of several sizes (TED transcripts stand in for a user's writing), and build time.
  --decode N: whole decodes of the first N clips of split B, alternating without / with a personal model
           (rest-of-talk text + 50,000 words of other talks) in the same process. Run under the heavy lock."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.plm_lib import P, ctx, arm_text
from hush.plm import PersonalLM
ap = argparse.ArgumentParser(); ap.add_argument('--decode', type=int, default=0); ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--reps', type=int, default=3)
a = ap.parse_args(); torch.set_num_threads(a.threads)
c = ctx(); talks = {}
for i in sorted(c): talks.setdefault(c[i]['talk'], c[i]['before'] + ' ' + c[i]['after'])
big = list(talks.values())
def corpus(n_words):
    out, n = [], 0
    for t in big:
        if n >= n_words: break
        w = t.split()[:n_words - n]; out.append(' '.join(w)); n += len(w)
    return out
if not a.decode:
    from hush.recognizer import ROOT
    units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
    tokens = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
    for n in (300, 3000, 50000, 300000):
        plm = PersonalLM(tokens); t0 = time.perf_counter()
        for t in corpus(n): plm.add(t)
        build = time.perf_counter() - t0
        seqs = [s for t in corpus(3000) for s in plm.pieces(t)]; flat = sum(seqs, [])
        logp = torch.randn(20, len(tokens)).log_softmax(-1)
        ys = [torch.tensor([[len(tokens) - 1] + flat[k * 37 + j: k * 37 + j + 12] for k in range(20)]) for j in range(200)]
        t0 = time.perf_counter()
        for y in ys: plm.fuse(logp, y)
        cold = (time.perf_counter() - t0) / len(ys)
        t0 = time.perf_counter()
        for _ in range(5):
            for y in ys: plm.fuse(logp, y)
        warm = (time.perf_counter() - t0) / len(ys) / 5
        print(json.dumps(dict(words=n, pieces=len(plm), histories=len(plm.total), build_s=round(build, 2),
                              us_per_step_first=round(1e6 * cold), us_per_step_repeat=round(1e6 * warm))), flush=True)
    sys.exit()
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
e = torch.load('/home/user/data/enc2_cache_300_200.pt', mmap=True)
rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True)
extra = corpus(50000)
T = {False: [], True: []}
for rep in range(a.reps + 1):                       # first pass warms up and is not counted
    for k in range(a.decode):
        for on in ((False, True) if (k + rep) % 2 == 0 else (True, False)):
            plm = None
            if on:
                plm = PersonalLM(rec.token_list); plm.add(arm_text(300 + k, 'rest'))
                for t in extra: plm.add(t)
            rec.set_personal_lm(plm)
            t0 = time.perf_counter(); rec.decode((e['e1'][k], e['e2'][k]), 10); dt = time.perf_counter() - t0
            if rep: T[on].append(dt)
# sanity: the personal model survives a rebuild of the decoder (new vocabulary) and can be taken out again
from hush.plm import FusedLM
rec.set_personal_lm(plm or PersonalLM(rec.token_list)); rec.set_vocabulary(['salmon'], 1.0); assert isinstance(rec.beam_search.scorers['lm'], FusedLM)
rec.set_personal_lm(None); rec.set_vocabulary([], 1.0); assert not isinstance(rec.beam_search.scorers['lm'], FusedLM)
off, on = np.array(T[False]), np.array(T[True]); d = on - off
rng = np.random.default_rng(0)
k = rng.integers(0, len(d), (5000, len(d))); ratio = 100 * d[k].sum(1) / off[k].sum(1)
print(json.dumps(dict(clips=a.decode, reps=a.reps, threads=a.threads, s_per_clip_without=round(float(off.mean()), 3), s_per_clip_with=round(float(on.mean()), 3),
                      added_percent=round(100 * float(d.sum() / off.sum()), 2), ci95=[round(float(np.percentile(ratio, 2.5)), 2), round(float(np.percentile(ratio, 97.5)), 2)])))
