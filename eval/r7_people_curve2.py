"""Second attack on the curve of docs/research/r7_idea_people.md: other damage, and another reader. One lip model at a time.
  python eval/r7_people_curve2.py run main S03:clean S03:blur10 ...     # reader: main, second, W01 (trained on W01), W01f (only its first stage trained)
  python eval/r7_people_curve2.py ruler main second W01 ...             # first-stage features of the seven ruler people, 60 clips each
  python eval/r7_people_curve2.py report
Damage: blurN (N pixels across the crop), conC (contrast times C, then 8 bit), holdN (only every N-th frame, held), smallF (mouth F times as large)."""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, cv2
from eval import cohort as C
from hush.recognizer import Recognizer, _swap_in
from hush.ensemble import SECOND_MODEL
R7 = os.path.join(os.path.dirname(C.DATA), 'r7'); O = f'{R7}/curve2'; os.makedirs(O, exist_ok=True)
RULER = ['S02', 'S06', 'S08', 'S09', 'S10', 'S12', 'W04']


def damage(x, how):
    if how == 'clean': return x
    k = how.rstrip('0123456789.'); v = float(how[len(k):])
    if k == 'blur': return np.stack([cv2.resize(cv2.resize(f, (int(v),) * 2, interpolation=cv2.INTER_AREA), (96, 96), interpolation=cv2.INTER_LINEAR) for f in x])
    if k == 'con': m = x.mean(); return np.clip(np.round((x - m) * v + m), 0, 255).astype(np.uint8)
    if k == 'hold': return x[np.arange(len(x)) // int(v) * int(v)]
    if k == 'small': M = cv2.getRotationMatrix2D((47.5, 47.5), 0, v); return np.stack([cv2.warpAffine(f, M, (96, 96), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE) for f in x])
    raise ValueError(how)


def reader(name):
    rec = Recognizer(beam=10, second_model=SECOND_MODEL if name == 'second' else None, lm_weight=.15)
    if name == 'second': rec.model.load_state_dict(rec.model2.state_dict()); rec._set_voting(False); rec.model2 = None
    elif name != 'main':
        sd = torch.load(f'{C.DATA}/base/{name[:3]}_two.pt', map_location='cpu')['main']; _swap_in(rec.model, {k: v for k, v in sd.items() if name[-1] != 'f' or 'frontend' in k}, rec._orig)
    H = {}; rec.model.encoder.frontend.register_forward_hook(lambda m, i, o: H.update(f=o[0] if isinstance(o, tuple) else o)); return rec, H


def run(name, cells):
    rec, H = reader(name)
    for cell in cells:
        s, how = cell.split(':'); p = f'{O}/{name}_{s}_{how}.pt'
        if os.path.exists(p): continue
        words = torch.load(f'{R7}/feat/{s}.pt', weights_only=False); out = {}
        for n, x, t in C.load(s, 'test')[:None if s[0] == 'W' else 25]:
            if n not in words: continue
            h = (rec(damage(x, how), nbest=1) or [{'text': ''}])[0]['text']; out[n] = dict(f=H['f'].reshape(-1, 512).numpy().astype('f2'), words=words[n]['words'], n=len(t.split()), wrong=C.errors(t, h))
        torch.save(out, p); print(name, cell, f"{100 * sum(o['wrong'] for o in out.values()) / sum(o['n'] for o in out.values()):.1f}% wrong", flush=True)


def ruler(name):
    rec, H = reader(name)
    for s in RULER:
        p = f'{O}/ruler_{name}_{s}.pt'
        if os.path.exists(p): continue
        words = torch.load(f'{R7}/feat/{s}.pt', weights_only=False); out = {}
        for n, x, _ in (C.load(s, 'rec20') + C.load(s, 'train'))[:60]:
            if n in words:
                with torch.inference_mode(): rec.model.encoder.frontend(rec.normalize(x).unsqueeze(0))
                out[n] = dict(f=H['f'].reshape(-1, 512).numpy().astype('f2'), words=words[n]['words'])
        torch.save(out, p)
    print('ruler', name, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    if sys.argv[1] == 'run': run(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == 'ruler': [ruler(n) for n in sys.argv[2:]]
    else: from eval.r7_people_curve2_report import report; report()
