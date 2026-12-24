"""Train FLARE on one person's clips from a store: hush/flare_train.py from the command line.
  python eval/r6_flare_train.py STORE TRAIN.json OUT.pt --size large --mode lora --streams lip [--epochs 5 --lr 3e-4]
TRAIN.json: [[key, text], ...]; STORE/<key>.npz holds lip and face. OUT.pt: what was learned (hush.flare_train.apply).
--streams lip: the clips have no face stream (as if only mouth crops were stored); --drop P: hide the face in P of the steps."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_flare_lib import DATA
from hush.flare import Flare
from hush.flare_train import apply, train


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('store'); ap.add_argument('train'); ap.add_argument('out'); ap.add_argument('--size', default='base'); ap.add_argument('--mode', default='front')
    ap.add_argument('--streams', default='lip+face'); ap.add_argument('--epochs', type=int, default=5); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--drop', type=float, default=0.); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--start', help='trained tensors to begin from'); a = ap.parse_args()
    torch.set_num_threads(a.threads); m = Flare.load(f'{DATA}/{a.size}/flare.pt')
    if a.start: apply(m, torch.load(a.start, weights_only=True))
    clips = []
    for k, t in json.load(open(a.train)):
        z = np.load(f'{a.store}/{k}.npz'); clips.append((z['lip'], z['face'] if 'face' in a.streams else None, t))
    sd = train(m, clips, a.mode, a.epochs, a.lr, a.drop, log=lambda s: print(s, flush=True)); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); torch.save(sd, a.out)
    print(a.out, f'{sum(v.numel() for v in sd.values()) / 1e6:.1f}M numbers trained on {len(clips)} clips')
