"""Word error rates of decoded clip stores: STORE FIRST.jsonl OTHER.jsonl ... (changes against the first file)."""
import sys, os, json; import numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_flare_lib import *
store=sys.argv[1]; ref=json.load(open(store+'/refs.json')); base=None
for f in sys.argv[2:]:
    r={}
    for l in open(f): d=json.loads(l); r[d['key']]=d
    ks=sorted(k for k in r if k in ref); n=[len(ref[k]['ref'].split()) for k in ks]
    e=[errors(ref[k]['ref'],norm(r[k]['nbest'][0]['text']) if r[k]['nbest'] else '') for k in ks]
    o=[min([errors(ref[k]['ref'],norm(h['text'])) for h in r[k]['nbest']] or [n[i]]) for i,k in enumerate(ks)]
    s=f"{os.path.basename(f):28s} {len(ks)} clips WER {100*sum(e)/sum(n):5.1f}  best-of-list {100*sum(o)/sum(n):5.1f}  exact {np.mean(np.array(e)==0):.0%}  {np.mean([r[k]['sec'] for k in ks]):.2f} s/clip(1 thread)"
    if base is None: base=(ks,e)
    elif ks==base[0]: s+='  vs first %+.1f [%+.1f, %+.1f]'%boot(base[1],e,n); s+=' by speaker [%+.1f, %+.1f]'%boot(base[1],e,n,[ref[k]['spk'] for k in ks])[1:]
    print(s)
