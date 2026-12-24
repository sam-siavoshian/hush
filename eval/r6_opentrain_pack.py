"""One small file with the changed layers of both models, in the form Recognizer(base_adapter=...) reads.

    python eval/r6_opentrain_pack.py --main runs/final_main --second runs/final_second --alpha 0.75 --out $OT/base_adapter.pt
    HUSH_BASE_ADAPTER=$OT/base_adapter.pt python -m hush.app       # instead of hush/webcam_base.pt; training starts from it too

The weights are stored already mixed (alpha 1 = as trained, 0 = the published model), in 16 bits. Not committed and not uploaded.
"""
import os, sys, glob, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT


def mixed(own, trained, alpha):
    return {k: own[k].detach().float().lerp(v.float(), alpha).half() for k, v in trained.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--main', required=True); ap.add_argument('--second', required=True); ap.add_argument('--alpha', type=float, default=.75); ap.add_argument('--out', required=True); a = ap.parse_args()
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    last = lambda run: torch.load(max(glob.glob(f'{OT}/{run}/ema_*.pt'), key=lambda f: int(f.split('_')[-1][:-3])), map_location='cpu')
    os.environ.pop('HUSH_BASE_ADAPTER', None); rec = Recognizer(beam=5, fast=False, second_model=SECOND_MODEL)
    sd = {'main': mixed(dict(rec.model.named_parameters()), last(a.main), a.alpha), 'second': mixed(dict(rec.model2.named_parameters()), last(a.second), a.alpha)}
    torch.save(sd, a.out); print(a.out, os.path.getsize(a.out), 'bytes,', {k: sum(v.numel() for v in s.values()) for k, s in sd.items()}, 'numbers')
