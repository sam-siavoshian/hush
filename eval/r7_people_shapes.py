"""ABX: is a word nearer to another take of the same word than to a different word? With the own words of a person as the ruler, and with other people's.
SAMEREC=1: own words of the same recording only. OWNONLY=1: skip other people."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import cohort as C
R7 = os.path.join(os.path.dirname(C.DATA), 'r7')
import sys,os,torch,numpy as np,json

O=os.environ.get('FEAT',f'{R7}/feat'); W=int(os.environ.get('W','6')); rng=np.random.default_rng(0)
D=json.load(open(os.path.join(C.HERE, 'r6_cohort_counts.json')))['0.15']
who=[s for s in ['S02','S03','S04','S06','S07','S08','S09','S10','S12','W01','W02','W03','W04'] if os.path.exists(f'{O}/{s}.pt')]
def toks(s,key):
    d=torch.load(f'{O}/{s}.pt',weights_only=False); X=np.concatenate([o[key] for o in d.values()]).astype('f4'); mu,sd=X.mean(0),X.std(0)+1e-3; F=[];M=[]
    for n,o in d.items():
        x=(o[key].astype('f4')-mu)/sd; ws=o['words']
        for j,(w,a,b) in enumerate(ws):
            c=round((a+b)/2)
            if len(w)<3 or c-W-2<0 or c+W+2>=len(x): continue
            F.append(x[c-W-2:c+W+3]); M.append((w,n,ws[j-1][0] if j else '',ws[j+1][0] if j+1<len(ws) else '',b-a))
    F=np.array(F); F/=np.linalg.norm(F,axis=-1,keepdims=True); return F,M
def sim(x,A):   # best small shift, mean frame cosine
    n=2*W+1; return np.max([np.einsum('td,ntd->n',x[2:2+n],A[:,k:k+n]) for k in range(5)],0)/n
def abx(X,MX,A,MA,same,nx=400):
    from collections import defaultdict
    ix=defaultdict(list); [ix[m[0]].append(i) for i,m in enumerate(MA)]; r=defaultdict(list); SR=os.environ.get('SAMEREC')=='1' and same; rc=lambda n:n.split('_')[1]; RC=np.array([rc(m[1]) for m in MA]); L=np.array([m[4] for m in MA]); l=np.array([len(m[0]) for m in MA]); W_=np.array([m[0] for m in MA]); N_=np.array([m[1] for m in MA])
    q=[i for i,m in enumerate(MX) if len(ix.get(m[0],[]))>0]; rng.shuffle(q)
    for i in q[:nx]:
        m=MX[i]; a=[j for j in ix[m[0]] if (not SR or RC[j]==rc(m[1])) and not(same and MA[j][1]==m[1]) and (MA[j][2]!=m[2] or not m[2]) and (MA[j][3]!=m[3] or not m[3])]
        if not a: continue
        b=np.where((W_!=m[0])&(abs(l-len(m[0]))<=1)&(abs(L-m[4])<=3)&(N_!=m[1])&((RC==rc(m[1]))|(not SR)))[0]
        if len(b)<5: continue
        b=rng.choice(b,min(60,len(b)),False); a=rng.choice(a,min(20,len(a)),False)
        sa=sim(X[i],A[a]); sb=sim(X[i],A[b]); r[m[0]].append((sa[:,None]>sb[None]).mean())
    return np.mean([np.mean(v) for v in r.values()]),len(r)
if __name__=='__main__':
    for key in ('f','e'):
        T={s:toks(s,key) for s in who}; R=[]
        for s in who:
            own,n=abx(*T[s],*T[s],True); cr=np.mean([abx(*T[s],*T[o],False,150)[0] for o in who if o!=s]) if len(who)>1 and not os.environ.get('OWNONLY') else np.nan
            c=D[s]; w=lambda a:100*sum(v[1] for v in c[a].values())/sum(v[0] for v in c[a].values())
            R.append((own,cr,w('none'),w('two'))); print(key,s,f'own {100*own:.1f} others {100*cr:.1f} gap {100*(own-cr):.1f} ({n} words) | wrong none {w("none"):.1f} two {w("two"):.1f}',flush=True)
        R=np.array(R)
        from scipy.stats import spearmanr
        print(key,'spearman own~none %.2f, others~none %.2f, gap~none %.2f, own~two %.2f'%tuple(spearmanr(a,b)[0] for a,b in ((R[:,0],R[:,2]),(R[:,1],R[:,2]),(R[:,0]-R[:,1],R[:,2]),(R[:,0],R[:,3]))))
