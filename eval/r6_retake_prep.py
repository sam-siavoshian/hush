"""Crops and encoder outputs of repeated sentences, for eval/r6_retake_eval.py.

  python eval/r6_retake_prep.py cremad  --procs 4      # /home/user/data/cremad/*.flv (authors' GitHub, ODbL)
  python eval/r6_retake_prep.py lombard --procs 4      # /home/user/data/lombard/lombardgrid_front.zip (Zenodo 3736465, CC BY 4.0)

Writes /home/user/data/retake/<set>/<clip>.npy (crops) and <clip>.pt (dict e1, e2: both models' encoder outputs, float16).
CREMA-D: 3 takes per person and sentence, drawn at random from the 6 emotions (3 intensities for IEO). Resumable.
"""
import sys, os, glob, json, random, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

OUT = '/home/user/data/retake'


def cremad_plan(per=3):
    """[(group id, [clip, ...])] in a fixed random order, so any finished part is a fair sample."""
    by = {}
    for f in sorted(x.strip('"') for l in open('/home/user/data/cremad_names.csv') for x in l.strip().split(',')[1:]):
        if f[:4].isdigit():
            by.setdefault('_'.join(f.split('_')[:2]), []).append(f)
    for k, v in by.items():
        random.Random(k).shuffle(v)
    return _shuffled([(k, v[:per]) for k, v in sorted(by.items())])


def lombard_plan():
    """Pairs (plain, Lombard) of one sentence by one person, only those the authors marked as spoken correctly."""
    out = []
    for f in sorted(glob.glob('/home/user/data/lombard/json/*.json')):
        ok = {}
        for x in json.load(open(f)):
            if x['STATUS'] == 'CORRECT': ok.setdefault(x['UTTERANCE'], set()).add(x['COND'])
        s = os.path.basename(f)[:-5]
        out += [(f'{s}_{u}', [f'{s}_p_{u}', f'{s}_l_{u}']) for u, c in sorted(ok.items()) if c >= {'p', 'l'}]
    return _shuffled(out)


def _shuffled(x):
    random.Random(1).shuffle(x); return x


PLAN = dict(cremad=cremad_plan, lombard=lombard_plan)
SRC = dict(cremad='/home/user/data/cremad/{}.flv', lombard='/home/user/data/lombard/front/lombardgrid/front/{}.mov')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('set', choices=['cremad', 'lombard']); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--part', type=int, default=-1); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if a.part < 0:
        import subprocess
        ps = [subprocess.Popen([sys.executable, *sys.argv, '--part', str(i)]) for i in range(a.procs)]
        sys.exit(max(p.wait() for p in ps))
    import torch
    from eval.e2e_cremad import HushPipeline, read_video
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL, load_second_model
    from eval.selfadapt_lib import _mmap_load
    _mmap_load()                             # the processes share the weights' memory
    torch.set_num_threads(1)
    rec = Recognizer(beam=5, second_model=SECOND_MODEL)
    rec.beam_search = rec.model.decoder = rec.model2.decoder = None
    clips = [(c, SRC[a.set].format(c)) for _, v in PLAN[a.set]()[:a.limit or None] for c in v]
    hp = HushPipeline(); os.makedirs(f'{OUT}/{a.set}', exist_ok=True); t0 = time.time(); n = 0
    for name, path in clips[a.part::a.procs]:
        p = f'{OUT}/{a.set}/{name}'
        if os.path.exists(p + '.pt') or os.path.exists(p + '.none') or not os.path.exists(path):
            continue
        fr, fps = read_video(path)
        c = hp.crops(fr, fps) if len(fr) > 10 else None
        if c is None:
            open(p + '.none', 'w').close(); continue
        np.save(p + '.npy', c)
        e1, e2 = rec.encode(c)
        torch.save(dict(e1=e1.half().clone(), e2=e2.half().clone()), p + '.tmp'); os.replace(p + '.tmp', p + '.pt')
        n += 1
        if n % 50 == 0: print(a.part, n, f'{(time.time() - t0) / n:.2f} s/clip', flush=True)


if __name__ == '__main__':
    main()
