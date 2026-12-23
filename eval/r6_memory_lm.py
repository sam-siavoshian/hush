"""Language-model weight 0.15 against 0.3 for untrained and personally trained models, same test sentences (paired).
  python eval/r6_memory_lm.py UNTRAINED.jsonl TRAINED.jsonl     files of r6_memory_run.py, each run once more with --lm 0.15"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_memory_lib import boot
D = {}
for t, f in zip('ut', sys.argv[1:3]):
    for r in map(json.loads, open(f)):
        if r['config'] in ('base', 'lm0.15'): D[t + r['config'], r['spk'], r['clip']] = (r['err'], r['words'])
K = sorted(set.intersection(*({k[1:] for k in D if k[0] == c} for c in ('ubase', 'ulm0.15', 'tbase', 'tlm0.15'))))
if '--same' in sys.argv:   # only cohort clips that both recognizers heard alike
    from r6_memory_cache import cohort_module; keep = cohort_module().identical({k[1]: 0 for k in K}); K = [k for k in K if k[1] in keep]
V = {c: [D[(c,) + k] for k in K] for c in ('ubase', 'ulm0.15', 'tbase', 'tlm0.15')}; G = [k[0] for k in K]
def wer(x, s=None): x = [v for v, g in zip(x, G) if s in (None, g)]; return 100 * sum(e for e, _ in x) / sum(w for _, w in x)
def show(name, a, b, both=True):
    d, s, t = boot(G, a, b)
    print(f'{name:34}' + (f'{wer(a):5.1f} -> {wer(b):4.1f} ' if both else ' ' * 14) + f'{d:+.1f}  sentences [{s[0]:+.1f}, {s[1]:+.1f}]  speakers [{t[0]:+.1f}, {t[1]:+.1f}]  ' + (', '.join(f'{q} {wer(a, q):.1f} -> {wer(b, q):.1f}' for q in sorted(set(G))) if both else ''))
def gain(a, b): return [(y[0] - x[0], x[1]) for x, y in zip(a, b)]
show('untrained, 0.3 -> 0.15', V['ubase'], V['ulm0.15']); show('trained, 0.3 -> 0.15', V['tbase'], V['tlm0.15'])
show('weight 0.3, untrained -> trained', V['ubase'], V['tbase']); show('weight 0.15, untrained -> trained', V['ulm0.15'], V['tlm0.15'])
show('effect of training, 0.15 minus 0.3', gain(V['ubase'], V['tbase']), gain(V['ulm0.15'], V['tlm0.15']), both=False)
