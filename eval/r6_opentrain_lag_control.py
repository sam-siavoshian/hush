"""Control for r6_opentrain_lag.py: does it find a shift put in on purpose? Also five talks that r6/activity tested too."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
import torch,numpy as np, r6_opentrain_data as D, r6_opentrain_lag as L
from hush.recognizer import Recognizer; from hush.adapt import Tokenizer,to_input; from r6_opentrain_fast import prepare,encode
torch.set_num_threads(3); rec=Recognizer(device='cpu',beam=5,fast=False); tok=Tokenizer(rec.token_list); m=prepare(rec.model).eval()
def lag(x,words):
    with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16): lo=m.ctc.ctc_lo(encode(m,to_input(x).unsqueeze(0)))
    return L.word_lags(lo.float().log_softmax(-1)[0].numpy(),words,tok)
C={}
for c in D.clips(all_clips=True): C.setdefault(c['talk'],[]).append(c)
for t in ('f2022_bim','f2021_qaops','f2021_reuse','f2021_tee_penglai','f2021_using_wireguard_vpn'):
    print(t,[round(float(np.median(d)),2) if (d:=lag(D.crops(c),c['words'])) is not None else None for c in C[t][:6]],flush=True)
r={}
for t in list(C)[3:200:16]:
    c=max(C[t],key=lambda c:c['n']*(c['n']<200)); x=D.crops(c); b=np.median(lag(x,c['words']))
    for s in (-1.5,-.5,.5,1.5):   # picture later by s: s seconds of the clip's first frame are put in front (earlier: cut off)
        k=int(abs(s)*25); y=np.concatenate([np.repeat(x[:1],k,0),x[:len(x)-k]]) if s>0 else np.concatenate([x[k:],np.repeat(x[-1:],k,0)])
        d=lag(y,c['words']); r.setdefault(s,[]).append(np.nan if d is None else np.median(d)-b-s)
for s,v in r.items(): print('shifted by',s,'found within 0.1 s:',int((np.abs(v)<.1).sum()),'of',len(v),'errors',np.round(v,2))
