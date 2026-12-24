"""Well-read people through a worse camera: words wrong per blur level, first-stage features kept.
  python eval/r7_people_curve.py S03 96,40,28,20,14,10,7,5,4   (needs r7_people_feats.py first)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import cohort as C
R7 = os.path.join(os.path.dirname(C.DATA), 'r7')
import sys,os,json,numpy as np,torch,cv2

from hush.recognizer import Recognizer; from hush.ensemble import SECOND_MODEL; from hush.adapt import to_input
torch.set_num_threads(1); O=R7; s=sys.argv[1]; levels=[int(x) for x in sys.argv[2].split(',')]; N=int(sys.argv[3]) if len(sys.argv)>3 else 25
os.makedirs(f'{O}/curve',exist_ok=True); rec=Recognizer(beam=10,second_model=SECOND_MODEL,quantize=True,lm_weight=.15); m=rec.model; d=torch.load(f'{O}/feat/{s}.pt',weights_only=False); H={}
m.encoder.frontend.register_forward_hook(lambda mod,i,o: H.update(f=(o[0] if isinstance(o,tuple) else o)))
for q in levels:
    p=f'{O}/curve/{s}_{q}.pt'
    if os.path.exists(p): continue
    out={}; e=w=0
    for n,x,_ in C.load(s,'test')[:N]:
        if n not in d: continue
        y=x if q==96 else np.stack([cv2.resize(cv2.resize(f,(q,q),interpolation=cv2.INTER_AREA),(96,96),interpolation=cv2.INTER_LINEAR) for f in x])
        with torch.inference_mode(): m.encoder.frontend(to_input(y).unsqueeze(0))
        f=H['f']; f=f.reshape(-1,f.shape[-1]).numpy().astype('f2'); h=(rec(y,nbest=1) or [{'text':''}])[0]['text']; t=C.text(n); k=C.errors(t,h); e+=k; w+=len(t.split()); out[n]=dict(f=f,words=d[n]['words'],wrong=k,n=len(t.split()))
    torch.save(out,p); print(s,q,f'{100*e/w:.1f}% of {w}',flush=True)
