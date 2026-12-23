"""One fixed look at the outside webcam test (r6/speed: eval/outside.jsonl, 94 clips, 26 speakers, not from FOSDEM). Never tune on it.
What is expected and how it is judged was written first: docs/research/r6_flare.md, "Outside FOSDEM".

  python eval/r6_flare_outside.py fetch LIST              # cut the clips from the publishers' videos; stops at the first refusal
  python eval/r6_flare_outside.py read LIST primary|secondary RUN.jsonl      # app settings, language model 0.15, 32-bit; once
  python eval/r6_flare_outside.py score LIST BASE.json RUN.jsonl ...         # BASE.json: {clip: errors} of today's Hush
For the open benchmark's report part, once (its clips: eval/openbench.py fetch --split report):
  python eval/r6_flare_outside.py read report today|primary|secondary RUN.jsonl
  python eval/r6_flare_outside.py table TODAY.jsonl RUN.jsonl ...            # by group, change against today's Hush, errors per clip
LIST and RUN hold what people say: they stay outside git. `read` takes --dev N to try the script on N benchmark dev clips instead."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = '/home/user/data/outside'
import numpy as np


def lines(p): return [json.loads(l) for l in open(p, encoding='utf-8')]


def fetch(path):
    os.environ['OPENBENCH_DATA'] = OUT; from eval import openbench as ob
    ob.same_video = lambda *a: True; os.makedirs(OUT + '/clips', exist_ok=True)      # the list has no thumbnails, on purpose
    for c in lines(path):
        r = ob._fetch(dict(c, fingerprint=None)); print(*r, flush=True)
        if any(x in r[1] for x in ('403', '429', '503', 'orbidden', 'Too Many')): sys.exit('refused or slowed: stopping')


def read(path, which, out, dev=0):
    import torch; torch.set_num_threads(4)
    from eval.openbench import meta
    from eval.r6_flare_lib import DATA
    from hush.ensemble import SECOND_MODEL
    from hush.flare_vote import FlareVoter
    from hush.recognizer import Recognizer
    r = Recognizer(beam=20, second_model=None if which == 'primary' else SECOND_MODEL, quantize=False, flare=None if which == 'today' else FlareVoter(f'{DATA}/large/flare.pt'))
    assert r.cfg['lm_weight'] == 0.15 and r.voting == (which != 'primary') and (which == 'today' or r.flare.active); print(which, r.cfg)
    C = meta('dev')[:dev] if dev else meta(path) if path == 'report' else lines(path); d = '/home/user/data/openbench' if dev or path == 'report' else OUT
    done = {x['id'] for x in lines(out)} if os.path.exists(out) else set()
    with open(out, 'a') as f:
        for c in C:
            if c['id'] not in done: f.write(json.dumps(dict(id=c['id'], nbest=r(np.load(f'{d}/clips/{c["id"]}.npy'), nbest=10))) + '\n'); f.flush()


def score(path, base, *runs):
    from eval.openbench import boot, edits, normalize
    C = lines(path); B = json.load(open(base)); E = [B] + [{c['id']: edits(c['text'], normalize(h[c['id']])) for c in C} for h in
         ({x['id']: x['nbest'][0]['text'] if x['nbest'] else '' for x in lines(p)} for p in runs)]
    for name, rows in [('all', C)] + [(o, [c for c in C if c['organiser'] == o]) for o in sorted({c['organiser'] for c in C})]:
        rate = lambda k: lambda q: 100 * sum(E[k][c['id']] for c in q) / sum(c['words'] for c in q)
        print(f'{name}: {len({c["speaker"] for c in rows})} speakers, {len(rows)} clips, {sum(c["words"] for c in rows)} words')
        for k, p in enumerate((base, *runs)):
            d = lambda q: rate(k)(q) - rate(0)(q); a, b = boot(rows, rate(k)); lo, hi = boot(rows, d); by = {s: d([c for c in rows if c['speaker'] == s]) for s in {c['speaker'] for c in rows}}
            print(f'  {os.path.basename(p):18s} {rate(k)(rows):5.1f}% ({a:.1f} to {b:.1f})' + (f'  change {d(rows):+.1f} ({lo:+.1f} to {hi:+.1f}); better for {sum(v < 0 for v in by.values())}, worse for {sum(v > 0 for v in by.values())}' if k else ''))
    for p, e in zip(runs, E[1:]): print('errors per clip', os.path.basename(p), json.dumps(e))


def table(base, *runs):
    from eval.openbench import read_run, wer_table
    B = read_run(base); print('today'); wer_table(B); print('errors per clip today', json.dumps({x['id']: x['err'] for x in B}))
    for p in runs: R = read_run(p); print(os.path.basename(p)); wer_table(R, B); print('errors per clip', os.path.basename(p), json.dumps({x['id']: x['err'] for x in R}))


if __name__ == '__main__':
    a = sys.argv[1:]; n = int(a.pop(a.index('--dev') + 1)) if '--dev' in a else 0; a = [x for x in a if x != '--dev']
    dict(fetch=fetch, read=lambda *x: read(*x, dev=n), score=score, table=table)[a[0]](*a[1:])
