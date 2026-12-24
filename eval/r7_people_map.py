"""The price of a stranger: one map per person, found without labels, with labels, or taken from another person. Needs scikit-learn.
  python eval/r7_people_map.py f [ridge, 30 was the registered run]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import cohort as C
R7 = os.path.join(os.path.dirname(C.DATA), 'r7')
# Isolated word slots (true borders). Foreign reader = linear classifier trained on the 12 other people. Joint = the same names smoothed over the person's
# own similarities, no labels. Told = the person's own labelled words of OTHER clips added. Accuracy within the common vocabulary.
import sys,torch,numpy as np
from eval.r7_people_shapes import toks,who,D
from collections import Counter
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
key=sys.argv[1]; T={s:toks(s,key) for s in who}; NV=150
cnt=Counter(m[0] for s in who for m in T[s][1]); V=[w for w,_ in cnt.most_common(NV)]; ix={w:i for i,w in enumerate(V)}
for s in who:
    F,M=T[s]; k=[i for i,m in enumerate(M) if m[0] in ix]; T[s]=(F[k][:,2:-2].reshape(len(k),-1),np.array([ix[M[i][0]] for i in k]),np.array([M[i][1] for i in k]))
rng=np.random.default_rng(0); allX=np.concatenate([T[s][0] for s in who]); pca=PCA(150,random_state=0,svd_solver='randomized').fit(allX[rng.choice(len(allX),min(5000,len(allX)),False)])
Z={s:pca.transform(T[s][0]) for s in who}; sd=np.concatenate(list(Z.values())).std(0)[:1]; Z={s:z/sd for s,z in Z.items()}
sm=lambda L:np.exp(L-L.max(1,keepdims=True))/np.exp(L-L.max(1,keepdims=True)).sum(1,keepdims=True); R=[]
for s in who:
    pass
LAM=float(sys.argv[2]) if len(sys.argv)>2 else 30.; d=50
def protos(oth):
    X=np.concatenate([Z[o] for o in oth]); y=np.concatenate([T[o][1] for o in oth]); mu=X.mean(0); M=np.array([(X[y==k].sum(0)+5*mu)/((y==k).sum()+5) for k in range(len(V))]); R_=X-M[y]; S=R_.T@R_/len(X); e,U=np.linalg.eigh(S+.05*np.trace(S)/len(S)*np.eye(len(S))); Wh=U/np.sqrt(e)
    B=(M-mu)@Wh; _,_,Vt=np.linalg.svd(B*np.sqrt(np.bincount(y,minlength=len(V))[:,None]),full_matrices=False); L=Wh@Vt[:d].T; pr=np.bincount(y,minlength=len(V))+1.; return lambda x:(x-mu)@L,(M-mu)@L,np.log(pr/pr.sum())
def post(X,M,lp): D2=(X**2).sum(1)[:,None]-2*X@M.T+(M**2).sum(1); return sm(-D2/2+lp)
def fit(X,G,M):   # map of the prototypes: M' = [M 1] B, ridge towards "no map"
    N=G.sum(0); Q=np.c_[M,np.ones(len(M))]; B0=np.r_[np.eye(d),np.zeros((1,d))]; P0=np.diag(np.r_[np.full(d,LAM),1.]); return np.linalg.solve(Q.T@(N[:,None]*Q)+P0,Q.T@(G.T@X)+P0@B0)
ap=lambda M,B:np.c_[M,np.ones(len(M))]@B
def em(X,M,lp):
    B=np.r_[np.eye(d),np.zeros((1,d))]
    for _ in range(15): B=fit(X,post(X,ap(M,B),lp),M)
    return B
acc=lambda P,t:100*(P.argmax(1)==t).mean(); rng=np.random.default_rng(0)
for s in who:
    oth=[o for o in who if o!=s]; f,M,lp=protos(oth); X=f(Z[s]); t,n=T[s][1],T[s][2]; r=[acc(post(X,M,lp),t)]
    r.append(acc(post(X,ap(M,em(X,M,lp)),lp),t))
    fold={c:i%5 for i,c in enumerate(rng.permutation(np.unique(n)))}; fo=np.array([fold[c] for c in n]); h=np.zeros(len(t))
    for k in range(5): tr=fo!=k; B=fit(X[tr],np.eye(len(V))[t[tr]],M); h[~tr]=post(X[~tr],ap(M,B),lp).argmax(1)==t[~tr]
    r.append(100*h.mean()); c=[]
    for o in rng.choice(oth,4,False): f2,M2,lp2=protos([k for k in oth if k!=o]); c.append(acc(post(f2(Z[s]),ap(M2,em(f2(Z[o]),M2,lp2)),lp2),t)-acc(post(f2(Z[s]),M2,lp2),t))
    r.append(r[0]+np.mean(c)); R.append(r); print(key,s,len(t),'no map %.1f | without labels %.1f | told %.1f | map of another %.1f'%tuple(r),flush=True)
R=np.array(R)
for i,nm in ((1,'without labels'),(2,'told'),(3,'map of another')): q=R[:,i]-R[:,0]; b=[rng.choice(q,len(q)).mean() for _ in range(5000)]; print(f'{key} {nm}: {q.mean():+.2f} ({np.percentile(b,2.5):+.2f} to {np.percentile(b,97.5):+.2f})')
q=R[:,1]-R[:,3]; b=[rng.choice(q,len(q)).mean() for _ in range(5000)]; print(f'own against other map {q.mean():+.2f} ({np.percentile(b,2.5):+.2f} to {np.percentile(b,97.5):+.2f}); share of the told gain {(R[:,1]-R[:,0]).mean()/(R[:,2]-R[:,0]).mean():.2f}')
