"""Measure two edge-case fixes on real mouth crops (CREMA-D, Hush pipeline):
  1. dim lighting: darkened clips with and without quality.fix_brightness
  2. long takes: several sentences mouthed in one go (with pauses), decoded whole vs. split at pauses."""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from eval.e2e_cremad import SENT
from hush.recognizer import Recognizer
from hush import quality

torch.set_num_threads(2)
rec = Recognizer(beam=20)
files = sorted(glob.glob('/home/user/data/cremad_crops/*_NEU_XX.npy'))
dec = lambda c: rec(c, nbest=1, tta=True)[0]['text']
ref = lambda f: SENT[os.path.basename(f).split('_')[1]]
res = {}

# 1. lighting
sub = files[::3]
rng = np.random.default_rng(0)
refs, normal, dark, fixed, touched = [], [], [], [], 0
for f in sub:
    c = np.load(f); refs.append(ref(f))
    touched += int(not np.array_equal(quality.fix_brightness(c), c))
    d = np.clip(255 * (c / 255.0) ** 1.6 * 0.45 + rng.normal(0, 3, c.shape), 0, 255).astype(np.uint8)  # dim + sensor noise
    normal.append(dec(c)); dark.append(dec(d)); fixed.append(dec(quality.fix_brightness(d)))
res['light'] = dict(n=len(sub), normal=jiwer.wer(refs, normal), dark=jiwer.wer(refs, dark), dark_fixed=jiwer.wer(refs, fixed),
                    normal_clips_changed=touched)
print(json.dumps(res['light']), flush=True)

# 2. long takes: 4 sentences of one actor joined with 1 s still pauses
by_actor = {}
for f in files:
    by_actor.setdefault(os.path.basename(f)[:4], []).append(f)
refs, whole, split, secs, ncut = [], [], [], [], []
for actor, fs in sorted(by_actor.items())[:12]:
    fs = fs[:4]
    parts, text = [], []
    for f in fs:
        c = np.load(f); parts += [c, np.repeat(c[-1:], 25, 0)]; text.append(ref(f))
    long = np.concatenate(parts)
    # landmarks are not stored with the crops; detect pauses from the crops' own frame differences instead
    motion = np.r_[0, np.abs(np.diff(long.astype(np.float32), axis=0)).mean((1, 2))]
    base = np.random.default_rng(1).normal(0, 5, (20, 2)); base[:, 0] += np.linspace(0, 40, 20)
    fake_lm = []
    for m in np.cumsum(motion):  # mouth shape changes in proportion to frame difference: still pause = no lip motion
        lm = np.zeros((68, 2)); lm[48:68] = base * [1, 1 + m / 100.0]; fake_lm.append(lm)
    cuts = quality.split_points(fake_lm); secs.append(len(long) / 25); ncut.append(len(cuts))
    refs.append(' '.join(text)); whole.append(dec(long))
    split.append(' '.join(dec(p) for p in np.split(long, cuts)))
res['long'] = dict(n=len(refs), seconds=round(float(np.mean(secs)), 1), cuts=ncut, whole=jiwer.wer(refs, whole), split=jiwer.wer(refs, split))
print(json.dumps(res['long']), flush=True)
for r, w, s in list(zip(refs, whole, split))[:3]:
    print('REF  ', r, '\nWHOLE', w, '\nSPLIT', s, '\n')
with open('eval/results.jsonl', 'a') as f:
    f.write(json.dumps(dict(tag='edge_cases', **res)) + '\n')
