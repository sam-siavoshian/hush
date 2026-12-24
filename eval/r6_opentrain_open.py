"""The open benchmark (r6/openbench) with the published weights and with a base adapter, 32-bit, both models voting, language model 0.15.

    python eval/r6_opentrain_open.py decode --split dev --tag base                       # resumable; WORKERS processes, 1 thread each
    python eval/r6_opentrain_open.py decode --split dev --tag final --adapter $OT/base_adapter.pt
    python eval/openbench.py compare $OPENBENCH_DATA/runs/r6ot_dev_base.jsonl $OPENBENCH_DATA/runs/r6ot_dev_final.jsonl [--part new]
"""
import os, sys, json, glob, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from eval import openbench as O

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['decode']); ap.add_argument('--split', default='dev'); ap.add_argument('--tag', required=True); ap.add_argument('--adapter'); a = ap.parse_args()
    import torch; torch.set_num_threads(1)
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    os.environ.pop('HUSH_BASE_ADAPTER', None); C = O.load(a.split); out = f'{O.DATA}/runs/r6ot_{a.split}_{a.tag}.jsonl'; os.makedirs(os.path.dirname(out), exist_ok=True)
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False, lm_weight=0.15, base_adapter=a.adapter); assert rec.voting and bool(rec.base) == bool(a.adapter)
    done = {json.loads(l)['id'] for f in glob.glob(out + '*') for l in open(f)}; C = [c for c in C if c['id'] not in done]; W = int(os.environ.get('WORKERS', 3)); kids = []
    for w in range(W):
        pid = os.fork()
        if pid: kids.append(pid); continue
        code = 1
        try:
            with open(f'{out}.{w}', 'a') as f:
                for c in C[w::W]: f.write(json.dumps(dict(id=c['id'], nbest=rec(c['crops'], nbest=10))) + '\n'); f.flush()
            code = 0
        finally: os._exit(code)
    bad = sum(os.waitpid(k, 0)[1] != 0 for k in kids)
    if bad: raise SystemExit(f'{bad} workers failed: run again, finished clips are kept')
    rows = {r['id']: r for f in glob.glob(out + '*') for r in map(json.loads, open(f))}
    with open(out + '.new', 'w') as f: f.writelines(json.dumps(r) + '\n' for r in rows.values())
    os.replace(out + '.new', out); [os.remove(f'{out}.{w}') for w in range(W) if os.path.exists(f'{out}.{w}')]; print(out, len(rows), 'clips')
