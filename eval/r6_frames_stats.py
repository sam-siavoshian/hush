"""WER and paired bootstrap intervals (over sentences and over speakers) of variants against the first one named.
  python eval/r6_frames_stats.py --part dev v:p0 v:p0+p.5 ..."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_frames_lib import *
ap = argparse.ArgumentParser(); ap.add_argument('--part', default='dev'); ap.add_argument('variants', nargs='+'); a = ap.parse_args()
R = {v: {(r := json.loads(l))['key']: r for l in open(f"{D}/hyp/{a.part}/{v.replace('/', '%')}.jsonl")} for v in a.variants}
K = sorted(set.intersection(*[set(r) for r in R.values()])); b = R[a.variants[0]]; n = [b[k]['n'] for k in K]; spk = [b[k]['spk'] for k in K]
print(f"{a.part}: {len(K)} sentences, {sum(n)} words, {len(set(spk))} speakers")
for v in a.variants:
    r = R[v]; e = [r[k]['err'] for k in K]; e0 = [b[k]['err'] for k in K]; d = boot(e, e0, n); s = boot(e, e0, n, spk)
    print(f"{v:28s} WER {100 * sum(e) / sum(n):5.1f}  change {d[0]:+5.1f} [{d[1]:+.1f},{d[2]:+.1f}] speakers [{s[1]:+.1f},{s[2]:+.1f}]  better/worse {sum(x < y for x, y in zip(e, e0))}/{sum(x > y for x, y in zip(e, e0))}"
          f"  best of 10 {100 * sum(min(words_err(r[k]['ref'], h[0]) for h in r[k]['nbest']) for k in K) / sum(n):5.1f}  dec {np.mean([r[k]['dec_s'] for k in K]):.1f}s")
