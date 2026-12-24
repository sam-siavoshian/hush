"""Do a person's own word shapes, compared with each other and without text, help to name them? Control: another person's words. Needs scikit-learn.
  python eval/r7_people_share.py f"""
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
    oth=[o for o in who if o!=s]; X=np.concatenate([Z[o] for o in oth]); y=np.concatenate([T[o][1] for o in oth]); c=LogisticRegression(alpha=33.0,max_iter=300).fit(X,y)
    x,t,n=Z[s],T[s][1],T[s][2]; P=np.full((len(x),len(V)),1e-9); P[:,c.classes_]=c.predict_proba(x); P/=P.sum(1,keepdims=True)
    u=x/np.linalg.norm(x,axis=1,keepdims=True); S=u@u.T; S[n[:,None]==n[None]]=-1
    def nb(S,k=8,tau=.05):
        j=np.argsort(-S,1)[:,:k]; v=np.exp((np.take_along_axis(S,j,1)-np.take_along_axis(S,j[:,:1],1))/tau); W=np.zeros_like(S); np.put_along_axis(W,j,v/v.sum(1,keepdims=True),1); return W
    W=nb(S); acc=lambda Q:100*(Q.argmax(1)==t).mean()
    def prop(P0,a,it=10):
        Q=P0
        for _ in range(it): m=np.log(1e-3+W@Q); Q=sm(np.log(P0+1e-9)+a*m)
        return Q
    lg=lambda Q:np.log(Q+1e-9)
    def msg(W,Q): return np.log((W@Q+1e-3*Q.mean(0)+1e-6)/(Q.mean(0)+1e-6))
    r=[acc(P)]; names=['foreign']
    for al in (.5,1,2): r.append(acc(sm(lg(P)+al*msg(W,P)))); names.append(f'own graph a{al}')
    Q=P
    for _ in range(8): Q=sm(lg(P)+.5*msg(W,Q))
    r.append(acc(Q)); names.append('own graph a0.5 iterated')
    # control: the same smoothing over ANOTHER person's equally many unlabelled words (classifier trained without both)
    cs={.5:[],1:[],2:[]}
    for o in rng.choice(oth,3,False):
        rest=[k for k in oth if k!=o]; c3=LogisticRegression(alpha=33.0,max_iter=200).fit(np.concatenate([Z[k] for k in rest]),np.concatenate([T[k][1] for k in rest]))
        full=lambda x:(lambda A:(A.__setitem__((slice(None),c3.classes_),c3.predict_proba(x)),A/A.sum(1,keepdims=True))[1])(np.full((len(x),len(V)),1e-9))
        Po=full(Z[o]); Ps=full(x); uo=Z[o]/np.linalg.norm(Z[o],axis=1,keepdims=True); g=rng.permutation(len(uo))[:len(x)]; Wo=nb(u@uo[g].T)
        for al in cs: cs[al].append(acc(sm(lg(Ps)+al*msg(Wo,Po[g])))-acc(Ps))
    for al in cs: r.append(acc(P)+np.mean(cs[al])); names.append(f"other person's graph a{al}")
    R.append(r); print(key,s,len(x),np.round(r,1),flush=True)
R=np.array(R); rng=np.random.default_rng(1)
for i,nm in enumerate(names): d=R[:,i]-R[:,0]; b=[rng.choice(d,len(d)).mean() for _ in range(4000)]; print(key,f'{nm:18} {R[:,i].mean():.1f}  change {d.mean():+.2f} ({np.percentile(b,2.5):+.2f} to {np.percentile(b,97.5):+.2f})')
