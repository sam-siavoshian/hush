"""  python eval/r6_memory_report.py FILE.jsonl [--ref base]     table: WER, change, 95% intervals over sentences and speakers"""
import sys, os, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_memory_lib import boot
ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--ref', default='base'); ap.add_argument('--refn', type=int); ap.add_argument('--same', action='store_true', help='only cohort clips that both recognizers heard alike')
a = ap.parse_args(); R = collections.defaultdict(dict)
for f in a.files:
    for r in map(json.loads, open(f)): R[r['config'], r['n']][r['spk'], r['clip']] = (r['err'], r['words'])
if a.same:
    from r6_memory_cache import cohort_module; keep = cohort_module().identical({k[1]: 0 for v in R.values() for k in v}); R = {c: {k: x for k, x in v.items() if k[1] in keep} for c, v in R.items()}
for (c, n), v in R.items():
    ref = next((R[k] for k in R if k[0] == a.ref and k[1] in (0, n if a.refn is None else a.refn)), None)
    if ref is None: continue
    ks = sorted(set(v) & set(ref))
    x, y = [ref[k] for k in ks], [v[k] for k in ks]; w = sum(q[1] for q in y); d, s, t = boot([k[0] for k in ks], x, y)
    sp = sorted({k[0] for k in ks}); up = sum(sum(v[k][0] - ref[k][0] for k in ks if k[0] == q) < 0 for q in sp); dn = sum(sum(v[k][0] - ref[k][0] for k in ks if k[0] == q) > 0 for q in sp)
    print(f'{c:22} n={n:<4} WER {100 * sum(q[0] for q in y) / w:5.1f}  change {d:+5.1f}  sentences [{s[0]:+.1f}, {s[1]:+.1f}]  speakers [{t[0]:+.1f}, {t[1]:+.1f}]  better/worse {up}/{dn} of {len(sp)}  ({len(ks)} sentences)')
