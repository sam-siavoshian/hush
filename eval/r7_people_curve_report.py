"""The one-curve test: x = word shapes told apart with other people's words as the ruler, y = words wrong. Blurred people fit the curve, untouched ones are compared with it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import cohort as C
R7 = os.path.join(os.path.dirname(C.DATA), 'r7')
import sys,os,torch,numpy as np,json
from eval import r7_people_shapes as A
from eval import cohort as C
O=R7; W=A.W; RUL=['S02','S06','S08','S09','S10','S12','W04']; Tr={r:A.toks(r,'f') for r in RUL}
def tk(d):
    X=np.concatenate([o['f'] for o in d.values()]).astype('f4'); mu,sd=X.mean(0),X.std(0)+1e-3; F=[];M=[]
    for n,o in d.items():
        x=(o['f'].astype('f4')-mu)/sd; ws=o['words']
        for j,(w,a,b) in enumerate(ws):
            c=round((a+b)/2)
            if len(w)<3 or c-W-2<0 or c+W+2>=len(x): continue
            F.append(x[c-W-2:c+W+3]); M.append((w,n,ws[j-1][0] if j else '',ws[j+1][0] if j+1<len(ws) else '',b-a))
    F=np.array(F); return F/np.linalg.norm(F,axis=-1,keepdims=True),M
def xval(d,skip=None):
    F,M=tk(d); return 100*np.mean([A.abx(F,M,*Tr[r],False,400)[0] for r in RUL if r!=skip])
P=[]
for s in ('S03','S04','S07'):
    for q in (96,40,28,20,14,10,7,5,4):
        p=f'{O}/curve/{s}_{q}.pt'
        if not os.path.exists(p): continue
        d=torch.load(p,weights_only=False); y=100*sum(o['wrong'] for o in d.values())/sum(o['n'] for o in d.values()); P.append((s,q,xval(d),y)); print('%s %3d  x %.1f  y %.1f'%P[-1],flush=True)
U=[]
for s in ['W01','W02','W03','W04','S02','S06','S08','S09','S10','S12']:
    f=f'{O}/feat/{s}.pt'
    if not os.path.exists(f): continue
    d=torch.load(f,weights_only=False); n=[c['name'] for c in C.clips(s,'test') if c['name'] in d][:25]; k=A.D[s]['none']; y=100*sum(k[i][1] for i in n)/sum(k[i][0] for i in n); U.append((s,xval({i:d[i] for i in n},s),y)); print('%s untouched x %.1f  y %.1f'%U[-1],flush=True)
x=np.array([p[2] for p in P]); y=np.array([p[3] for p in P])
from scipy.optimize import curve_fit
g=lambda x,a,b:100/(1+np.exp(a*(x-b))); (a,b),_=curve_fit(g,x,y,p0=[.5,65],maxfev=20000); print('curve: slope %.2f, half at x=%.1f, rms %.1f'%(a,b,np.sqrt(np.mean((g(x,a,b)-y)**2))))
l=np.polyfit(x,y,1); print('straight line rms %.1f'%np.sqrt(np.mean((np.polyval(l,x)-y)**2)))
r=[(s,round(v-g(u,a,b),1)) for s,u,v in U]; print('distance from the curve',r); print('mean |distance| W01-W03 %.1f'%np.mean([abs(d) for s,d in r if s in('W01','W02','W03')]))
if 'own' in sys.argv:   # what blur costs the ruler of a person's own words (25 clips, few words)
    for s in ('S03','S04','S07'):
        for q in (96,20,14,10,7,5):
            F,M=tk(torch.load(f'{O}/curve/{s}_{q}.pt',weights_only=False)); print(s,q,'own ruler %.1f'%(100*np.mean([A.abx(F,M,F,M,True,1000)[0] for _ in range(3)])))
