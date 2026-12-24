"""Scores the sealed sitting. Written, tried on dev and committed before the sealed part was opened. Prints rates only: no id, no text.

  python eval/r6_openbench_sealed_score.py LIST.jsonl SITTING.json ARMS.json      # outputs of r6_openbench_sitting.py and r6_openbench_arms.py

A gain counts when the 95% interval of the change over speakers (2,000 draws, seed 0) lies below zero on all clips. Everything is shown whatever it says."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import boot

NAME = dict(before='1  Hush before this round', today='2  Hush today, before c25', primary='3  main + FLARE', secondary='3b both + FLARE', trained='A  c25', trained_flare='B  both c25 + FLARE', trained_main_flare='B1 main c25 + FLARE')
PAIRS = [('today', 'before', 'described'), ('primary', 'today', 'COUNTS for FLARE'), ('primary', 'before', 'described'), ('secondary', 'today', 'described'),
         ('trained', 'today', 'COUNTS for c25'), ('trained_flare', 'secondary', 'COUNTS for c25 together with FLARE'), ('trained_main_flare', 'primary', 'described')]
C = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8') if l.strip()]; X, Y = (json.load(open(f)) for f in sys.argv[2:4])
assert X['words'] == Y['words']; R = {**X, **Y}; W = R['words']; ids = {c['id'] for c in C}
for a in NAME: assert set(R[a]) == ids == set(W), f'{a}: not every clip was read'
parts = [('all', C), ('webcam', [c for c in C if c['kind'] == 'webcam']), ('studio or field', [c for c in C if c['kind'] != 'webcam']), ('with a rare word', [c for c in C if c['rare']]), ('without a rare word', [c for c in C if not c['rare']])]
for name, q in parts:
    w = lambda r: sum(W[c['id']] for c in r); print(f'\n{name}: {len({c["speaker"] for c in q})} speakers, {len(q)} clips, {w(q)} words')
    for a, n in NAME.items():
        f = lambda r: 100 * sum(R[a][c['id']] for c in r) / w(r); lo, hi = boot(q, f); print(f'  {n:28s}{sum(R[a][c["id"]] for c in q):5d} wrong {f(q):5.1f}% ({lo:.1f} to {hi:.1f})')
    for a, b, why in PAIRS:
        f = lambda r: 100 * sum(R[a][c['id']] - R[b][c['id']] for c in r) / w(r); lo, hi = boot(q, f); s = [f([c for c in q if c['speaker'] == k]) for k in {c['speaker'] for c in q}]
        v = f' -> {"PASSES" if hi < 0 else "DOES NOT PASS"}' if name == 'all' and why.startswith('COUNTS') else ''
        print(f'  {NAME[a].split()[0]:>2s} against {NAME[b].split()[0]:2s} {f(q):+5.1f} ({lo:+.1f} to {hi:+.1f}); speakers better {sum(x < 0 for x in s)}, worse {sum(x > 0 for x in s)}; {why if name == "all" else "described"}{v}')
