"""First-stage and encoder features of every clip, with word borders from a forced alignment of the true text (webcam people: aligned by their own trained model).
  python eval/r7_people_feats.py S02 W01 ...   -> data only on this machine, it holds words
Document: docs/research/r7_idea_people.md"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import cohort as C
R7 = os.path.join(os.path.dirname(C.DATA), 'r7')
import sys,os,numpy as np,torch

from hush.recognizer import Recognizer; from hush.adapt import to_input, Tokenizer
torch.set_num_threads(1); O=f'{R7}/feat'; os.makedirs(O,exist_ok=True); who=sys.argv[1:]
rec=Recognizer(beam=5); m=rec.model.eval(); tok=Tokenizer(rec.token_list); [p.requires_grad_(False) for p in m.parameters()]
import torchaudio.functional as AF
H={}
def enc(x):
    h=m.encoder.frontend.register_forward_hook(lambda mod,i,o: H.update(f=o[0] if isinstance(o,tuple) else o))
    with torch.inference_mode(): e,_=m.encoder(x.unsqueeze(0),None)
    h.remove(); f=H['f']; return f.reshape(-1,f.shape[-1]),e[0]
for s in who:
    ad=f'{C.DATA}/base/{s}_two.pt' if s[0]=='W' else '/none'; jobs=[c for sp in ('test','rec20','train') for c in C.clips(s,sp)]; crops={n:x for sp in ('test','rec20','train') for n,x,_ in C.load(s,sp)}
    out={}; import time; t0=time.time()
    for c in jobs:
        n=c['name']; f,e=enc(to_input(crops[n])); lp=torch.log_softmax(m.ctc.ctc_lo(e),-1); (len(out)==10 and print(s,'10 clips',time.time()-t0,flush=True)); out[n]=dict(f=f.numpy().astype('f2'),e=e.numpy().astype('f2'),lp0=lp)
    if os.path.exists(ad): rec.load_adapter(ad)
    for c in jobs:
        n=c['name']; o=out[n]; y=tok(C.text(n)); w=[]; i=-1
        for p in [rec.token_list[t] for t in y]:
            i+=p.startswith('\u2581') or i<0; w.append(i)
        if os.path.exists(ad): _,e=enc(to_input(crops[n])); lp=torch.log_softmax(m.ctc.ctc_lo(e),-1)
        else: lp=o['lp0']
        try: a,sc=AF.forced_align(lp[None],torch.tensor([y]),blank=0)
        except Exception as ex: print(n,ex); del out[n]; continue
        a=a[0].numpy(); k=-1; prev=0; fr=[]
        for t,v in enumerate(a):
            if v!=0 and v!=prev: k+=1; fr.append(t)
            prev=v
        o['words']=[(C.text(n).split()[j] if max(w)+1==len(C.text(n).split()) else '?', min(t for t,ww in zip(fr,w) if ww==j), max(t for t,ww in zip(fr,w) if ww==j)) for j in range(max(w)+1)]
        o['score']=float(sc.mean()); o.pop('lp0')
    rec._restore() if hasattr(rec,'_restore') else None
    if os.path.exists(ad):
        rec=Recognizer(beam=5); m=rec.model.eval(); [p.requires_grad_(False) for p in m.parameters()]
    torch.save(out,f'{O}/{s}.pt'); print(s,len(out),np.mean([o['score'] for o in out.values()]),flush=True)
