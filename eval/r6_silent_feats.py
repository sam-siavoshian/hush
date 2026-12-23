"""Cache what Hush's lip model sees for each whisper-database clip: front-end output (512) and encoder layers.
  python eval/r6_silent_feats.py            # resumable; -> /home/user/data/avw_feats/<clip>.pt  dict(front, l3, l6, l9, l12) half"""
import os, sys, glob, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from hush.recognizer import Recognizer
IN, OUT = '/home/user/data/avw_crops', '/home/user/data/avw_feats'
LAYERS = (3, 6, 9, 12)


def light_encoder():
    """The first model's encoder alone (no decoder, no language model)."""
    import json, argparse, gc
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from hush.recognizer import B
    args = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); args = args if isinstance(args, dict) else args[2]
    m = E2E(5049, argparse.Namespace(**args)); sd = torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth', map_location='cpu', mmap=True)
    m.load_state_dict(sd); enc = m.encoder.eval(); m.encoder = None; del m, sd; gc.collect()
    for p in enc.parameters(): p.requires_grad_(False)
    return enc


@torch.no_grad()
def layers(enc, crops):
    x = Recognizer.normalize(crops); f = enc.frontend(x.unsqueeze(0)); h = enc.embed(f); out = dict(front=f[0].half())
    for i, blk in enumerate(enc.encoders):
        h, _ = blk(h, None)
        if i + 1 in LAYERS:
            y = h[0] if isinstance(h, tuple) else h
            if i + 1 == len(enc.encoders) and enc.normalize_before: y = enc.after_norm(y)
            out[f'l{i + 1}'] = y[0].half()
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); torch.set_num_threads(int(os.environ.get('NT', 4)))
    todo = [f for f in sorted(glob.glob(f'{IN}/*.npz')) if '.tmp' not in f and not os.path.exists(f'{OUT}/{os.path.basename(f)[:-4]}.pt')]
    enc = light_encoder(); t0 = time.time(); print(len(todo), 'to do', flush=True)
    for k, f in enumerate(todo):
        o = f'{OUT}/{os.path.basename(f)[:-4]}.pt'
        torch.save(layers(enc, np.load(f)['v']), o + '.p'); os.replace(o + '.p', o)
        if k % 100 == 0: print(k, f'{time.time() - t0:.0f}s', flush=True)
    print('done', len(glob.glob(f'{OUT}/*.pt')))
