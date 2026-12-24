"""The seed test: tell the reader the first true word (or three) and count the OTHER words that become right.
  python eval/r7_people_seed.py W01 S03:14   (S03 blurred to 14 pixels)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import cohort as C
R7 = os.path.join(os.path.dirname(C.DATA), 'r7')
import sys,os,json,numpy as np,torch,cv2

from hush.recognizer import Recognizer; from hush.ensemble import SECOND_MODEL,build_beam_search; from hush.adapt import Tokenizer
from espnet.nets.scorer_interface import BatchScorerInterface
torch.set_num_threads(1); O=R7
os.makedirs(f'{O}/seed',exist_ok=True)
class Prefix(BatchScorerInterface):
    ids=[]
    def init_state(self,x): return None
    def batch_init_state(self,x): return None
    def batch_score(self,ys,states,xs):
        o=torch.zeros(len(ys),V); i=ys.shape[1]-1
        if i<len(self.ids): o[:]=-1e5; o[:,self.ids[i]]=0
        return o,[None]*len(ys)
    def score(self,y,state,x): o,_=self.batch_score(y[None],None,None); return o[0],None
rec=Recognizer(beam=10,second_model=SECOND_MODEL,quantize=True,lm_weight=.15); V=len(rec.token_list); tok=Tokenizer(rec.token_list); pf=Prefix()
rec.beam_search,rec._set_second=build_beam_search(rec,rec.model2,rec.second_weight,{'prefix':(pf,1.0)}); rec.beam_search.to('cpu').eval(); rec._quantize_lm()
def hits(r,h):   # which reference words are matched, by edit distance
    r,h=r.split(),h.split(); D=np.zeros((len(r)+1,len(h)+1),int); D[:,0]=range(len(r)+1); D[0]=range(len(h)+1)
    for i in range(1,len(r)+1):
        for j in range(1,len(h)+1): D[i,j]=min(D[i-1,j]+1,D[i,j-1]+1,D[i-1,j-1]+(r[i-1]!=h[j-1]))
    i,j=len(r),len(h); ok=[0]*len(r)
    while i and j:
        if D[i,j]==D[i-1,j-1]+(r[i-1]!=h[j-1]): ok[i-1]=int(r[i-1]==h[j-1]); i-=1; j-=1
        elif D[i,j]==D[i-1,j]+1: i-=1
        else: j-=1
    return ok
for a in sys.argv[1:]:
    s,q=(a.split(':')+['96'])[:2]; q=int(q); out={}; p=f'{O}/seed/{s}_{q}.json'
    if os.path.exists(p): continue
    for n,x,_ in C.load(s,'test')[:25]:
        if q!=96: x=np.stack([cv2.resize(cv2.resize(f,(q,q),interpolation=cv2.INTER_AREA),(96,96),interpolation=cv2.INTER_LINEAR) for f in x])
        t=C.text(n).replace('-',' '); r={}
        for k in (0,1,3):
            pf.ids=tok(' '.join(t.split()[:k])) if k else []
            try: h=(rec(x,nbest=1) or [{'text':''}])[0]['text']
            except Exception as e: h=''; print('fail',n,k,repr(e)[:80])
            r[k]=(hits(t,h),C.errors(t,h))
        out[n]=r
    json.dump(out,open(p,'w')); g={}
    for k in (1,3):
        told=sum(min(k,len(r[0][0]))-sum(r[0][0][:k]) for r in out.values()); more=sum(sum(r[k][0][k:])-sum(r[0][0][k:]) for r in out.values()); g[k]=(told,more,more/max(1,told))
    N=sum(len(r[0][0]) for r in out.values()); print(a,f'words {N}, wrong {100*sum(r[0][1] for r in out.values())/N:.1f}%',{k:f'told {v[0]}, others gained {v[1]}, R {v[2]:.2f}' for k,v in g.items()},'prefix kept',sum(all(r[1][0][:1]) for r in out.values()),flush=True)
