"""Baseline table: each model alone, both, both with --context (true text before). Needs the runs of `openbench.py decode` and `context`.

  python eval/r6_openbench_baselines.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import DATA, read_run, groups, boot, wer

for s in ('report', 'dev'):
    b = {k: read_run(f'{DATA}/runs/{s}_{k}.jsonl') for k in ('main', 'second', 'both', 'both_context') if os.path.exists(f'{DATA}/runs/{s}_{k}.jsonl')}; n = len(b['both']); b = {k: v for k, v in b.items() if len(v) == n}
    print(f'\n{s}: {n} clips, {len({r["speaker"] for r in b["both"]})} speakers. WER in percent (95% interval over speakers)\n{"":26s}' + ''.join(f'{k:>22s}' for k in b))
    for g in [g for g, _ in groups(b['both'])]:
        R = {k: dict(groups(v))[g] for k, v in b.items()}
        if len({r['speaker'] for r in R['both']}) > 1: print(f'{g:36s}' + ''.join('%6.1f (%2.0f to %3.0f)     ' % (wer(r), *boot(r, wer)) for r in R.values()))
    for a, c in (('main', 'second'), ('main', 'both'), ('both', 'both_context')):
        if c not in b: continue
        m = {r['id']: r['err'] for r in b[a]}; x = [dict(r, base=m[r['id']]) for r in b[c]]; q = lambda z: wer(z) - wer(z, 'base'); o = []
        for name, z in (('all', x), ('studio', [r for r in x if r['kind'] != 'webcam']), ('webcam', [r for r in x if r['kind'] == 'webcam'])): o.append('%s %+.1f (%+.1f to %+.1f)' % (name, q(z), *boot(z, q)))
        print(f'  change {a} -> {c}: ' + '; '.join(o))
