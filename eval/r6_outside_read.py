"""Read the frozen outside test set (eval/outside.jsonl), for testing only: never train or tune on it.

    python eval/r6_outside_read.py fetch                      # download and crop the clips (needs ffmpeg)
    python eval/r6_outside_read.py read RUN.jsonl             # both models, the app's settings, 32-bit
    python eval/r6_outside_read.py score RUN.jsonl [RUN2]     # words wrong, 95% interval over speakers, by organiser; two runs: the difference
    python eval/r6_outside_read.py clips RUN.jsonl            # errors per clip, for a paired comparison between machines

`read` takes --dev N to try the script on N benchmark dev clips instead.
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
os.environ.setdefault('OPENBENCH_DATA', '/home/user/data/outside')
import numpy as np
from eval import openbench as ob
LIST = f'{ROOT}/eval/outside.jsonl'
clips = lambda: [json.loads(l) for l in open(LIST)]


def fetch():
    from multiprocessing import get_context
    ob.same_video = lambda *a: True   # the list has no thumbnails, on purpose
    os.makedirs(f'{ob.DATA}/clips', exist_ok=True)
    for c in clips(): print(*ob._fetch(dict(c, fingerprint=None)))


def read(out, dev=0):
    import torch; torch.set_num_threads(int(os.environ.get('OPENBENCH_THREADS', os.cpu_count())))
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False); assert r.voting, 'second model missing: bash setup_hush.sh'
    C = [json.loads(l) for l in open(f'{ob.LISTS}/dev.jsonl')][:dev] if dev else clips(); d = '/home/user/data/openbench' if dev else ob.DATA
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    with open(out, 'a') as f:
        for c in C:
            if c['id'] not in done: f.write(json.dumps(dict(id=c['id'], nbest=r(np.load(f'{d}/clips/{c["id"]}.npy'), nbest=10))) + '\n'); f.flush()


def score(*runs):
    H = [{x['id']: x['nbest'][0]['text'] if x['nbest'] else '' for x in map(json.loads, open(p))} for p in runs]; R = []
    for c in clips(): R.append(dict(c, **{f'e{k}': ob.edits(c['text'], ob.normalize(h[c['id']])) for k, h in enumerate(H)}))
    rate = lambda k: lambda rows: 100 * sum(r[f'e{k}'] for r in rows) / sum(r['words'] for r in rows)
    diff = lambda rows: rate(1)(rows) - rate(0)(rows); parts = [('all', R)] + [(o, [r for r in R if r['organiser'] == o]) for o in sorted({r['organiser'] for r in R})]
    for name, rows in parts:
        head = f'{name:25s} {len({r["speaker"] for r in rows}):3d} speakers {len(rows):3d} clips {sum(r["words"] for r in rows):5d} words'
        for k in range(len(H)): lo, hi = ob.boot(rows, rate(k)); head += f'   {rate(k)(rows):5.1f}% wrong ({lo:.1f} to {hi:.1f}), {sum(r[f"e{k}"] == 0 for r in rows)} whole sentences right'
        if len(H) == 2: lo, hi = ob.boot(rows, diff); head += f'   difference {diff(rows):+.1f} ({lo:+.1f} to {hi:+.1f})'
        print(head)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'fetch': fetch()
    elif a[0] == 'read': read(a[1], int(a[a.index('--dev') + 1]) if '--dev' in a else 0)
    elif a[0] == 'clips':   # errors per clip: enough for a paired comparison between machines, without anybody's guesses
        H = {x['id']: x['nbest'][0]['text'] if x['nbest'] else '' for x in map(json.loads, open(a[1]))}
        print(json.dumps({c['id']: ob.edits(c['text'], ob.normalize(H[c['id']])) for c in clips()}))
    else: score(*a[1:])
