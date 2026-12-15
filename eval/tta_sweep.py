"""Multi-view test-time augmentation: average encoder features over shifted 88x88 crops (the model was trained with
random 88x88 crops of the 96x96 mouth ROI) and their mirror images. Hard open-vocabulary sentences (LRS3 test)."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from eval.bench import load_clips
from hush.recognizer import Recognizer

ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=100); ap.add_argument('--offset', type=int, default=200)
ap.add_argument('--configs', default='none,flip,flip_s2,flip_s4'); ap.add_argument('--beam', type=int, default=20)
a = ap.parse_args(); torch.set_num_threads(4)
clips = load_clips(a.n, a.offset); refs = [r for _, r in clips]
rec = Recognizer(beam=a.beam)

def views(name):
    shifts = [(0, 0)]
    if name.endswith('_s2'): shifts += [(2, 0), (-2, 0), (0, 2), (0, -2)]
    if name.endswith('_s4'): shifts += [(4, 0), (-4, 0), (0, 4), (0, -4)]
    flips = [False, True] if name.startswith('flip') else [False]
    return [(dy, dx, f) for dy, dx in shifts for f in flips]

@torch.no_grad()
def encode(v, vs):
    out = 0
    for dy, dx, f in vs:
        x = torch.as_tensor(v).float() / 255.0
        t, l = 4 + dy, 4 + dx
        x = x[:, t:t + 88, l:l + 88]
        if f: x = x.flip(-1)
        x = ((x - 0.421) / 0.165).unsqueeze(0).unsqueeze(0)
        out = out + rec.model.encoder(x, None)[0].squeeze(0)
    return out / len(vs)

for name in a.configs.split(','):
    vs = views(name); t0 = time.time(); hyps = []
    for v, _ in clips:
        nb = rec.decode(encode(v, vs), nbest=1); hyps.append(nb[0]['text'] if nb else '')
    w = jiwer.wer(refs, [h or '<e>' for h in hyps])
    out = dict(tag=f'tta_{name}', n=a.n, offset=a.offset, beam=a.beam, wer=round(w, 4), sec_per_clip=round((time.time() - t0) / a.n, 2))
    print(json.dumps(out), flush=True)
    with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(out) + '\n')
