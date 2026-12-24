"""GRID (Zenodo 3625687, CC BY 4.0), file names and word times only: what gives B/P and D/T away among pairs of the same person and the same first word? And what can the replication's plan find?
  python -I eval/r7_scout_grid.py listing.json alignments.zip     # listing: {person: [[name, ...], ...]}"""
import sys,json,zipfile,hashlib,numpy as np
from collections import defaultdict
L={p:[f[0] for f in v] for p,v in json.load(open(sys.argv[1])).items()}; H=lambda *x:hashlib.sha256('|'.join(x).encode()).hexdigest()
def chosen(per):
    return [(p,n) for p,f in L.items() for l in 'bpdt' for w in 'blps' for n in sorted((n for n in f if n[3]==l and n[0]==w and len(n)==6),key=lambda n:H(p,n))[:per]]
z=zipfile.ZipFile(sys.argv[2]); W={x.split('/')[-1][:-6]:x for x in z.namelist() if x.endswith('.align') and 'MACOSX' not in x}
def times(p,n):
    k=W.get(n)      # by sentence, not by folder: 19 of 33 people have another number in alignments.zip than in the video zips; each sentence occurs for one person only
    if not k: return None
    r=[l.split() for l in z.read(k).decode().splitlines()]; r=[(int(a),int(b),w) for a,b,w in r if w not in('sil','sp')]
    return [(a/25000,b/25000) for a,b,_ in r] if len(r)==6 else None
def order(C,x,pair):
    out=[]
    for p in L:
        a,b=([(n[0],x[p,n]) for q,n in C if q==p and n[3]==l and (p,n) in x] for l in pair); o=[(v>u)+.5*(v==u) for w,u in a for y,v in b if w==y]
        if o: out.append(np.mean(o))
    v=np.array(out); g=np.random.default_rng(0); m=v[g.integers(len(v),size=(4000,len(v)))].mean(1); return f'{100*v.mean():5.1f} ({100*np.quantile(m,.025):.1f} to {100*np.quantile(m,.975):.1f})'
for per in(5,99):
    C=chosen(per); print('\nat most',per,'per letter and first word:',len(C),'recordings;',{l:sum(n[3]==l for _,n in C) for l in 'bpdt'})
    for pair in('bp','dt'):
        print(pair,'same-first-word pairs per person %.0f'%np.mean([sum(sum(1 for q,n in C if q==p and n[3]==pair[0] and n[0]==w)*sum(1 for q,n in C if q==p and n[3]==pair[1] and n[0]==w) for w in 'blps') for p in L]))
        for pos,name in((1,'colour'),(2,'word before'),(4,'digit after'),(5,'last word'),((1,2,4,5),'all four')):
            P=pos if isinstance(pos,tuple) else (pos,); x={}
            for p in L:      # odds of the letter given first word and the other word, learned on other people
                c=[defaultdict(lambda:[.5,.5]) for _ in P]
                for q,n in C:
                    if q!=p and n[3] in pair:
                        for d,k in zip(c,P): d[n[0],n[k]][pair.index(n[3])]+=1
                for q,n in C:
                    if q==p and n[3] in pair: x[p,n]=sum(np.log(d[n[0],n[k]][1]/d[n[0],n[k]][0]) for d,k in zip(c,P))
            print(f'   {name:12s} {order(C,x,pair)}')
        T={(p,n):times(p,n) for p,n in C if n[3] in pair}; T={k:t for k,t in T.items() if t}
        for name,f in(('letter length',lambda t:t[3][1]-t[3][0]),('letter starts',lambda t:t[3][0]),('letter ends',lambda t:t[3][1]),('word before, length',lambda t:t[2][1]-t[2][0]),('digit, length',lambda t:t[4][1]-t[4][0]),('speech without letter',lambda t:t[5][1]-t[0][0]-t[3][1]+t[3][0])): print(f'   {name:22s} {order(C,{k:f(t) for k,t in T.items()},pair)}   n {len(T)}')
g=np.random.default_rng(0)
from scipy.stats import spearmanr,norm
print('\nhow often does "do people differ" (split halves, interval over people above 0) find a true spread? letters per half and first word as chosen')
for per in(5,99):
    C=chosen(per); N={(p,l,w):[sum(1 for q,n in C if q==p and n[3]==l and n[0]==w and int(H('half',p+n),16)%2==h) for h in(0,1)] for p in L for l in 'bpdt' for w in 'blps'}
    for sd in(0,.05,.1,.15):
        hit=[];rr=[]
        for _ in range(60):
            mu=np.sqrt(2)*norm.ppf(np.clip(g.normal(.72,sd,len(L)),.05,.97)); X=[]
            for h in(0,1):
                r=[]
                for p,m in zip(L,mu):
                    u=[]
                    for a,b in('bp','dt'):
                        s=c=0
                        for w in 'blps':
                            i,j=N[p,a,w][h],N[p,b,w][h]
                            if i and j: s+=(g.normal(m,1,j)[:,None]>g.normal(0,1,i)[None]).sum(); c+=i*j
                        u.append(s/c if c else np.nan)
                    r.append(np.nanmean(u))
                X.append(r)
            X=np.array(X); k=g.integers(len(L),size=(200,len(L))); hit.append(np.quantile([spearmanr(X[0][q],X[1][q])[0] for q in k],.025)>0); rr.append(spearmanr(*X)[0])
        print(f'  at most {per}: true spread between people {100*sd:.0f} points: correlation {np.mean(rr):+.2f}, found {100*np.mean(hit):.0f}%')
print('\nGRID is crossed: word before (4) x digit after (10): how many cells hold all of B, P, D and T?')
B='bpdt'; O='mnqusx'; full=[]
for p,f in L.items():
    S={(n[3],n[2],n[4]) for n in f if len(n)==6}; full.append(sum(all((l,w,d) in S for l in B) for w in 'abiw' for d in '123456789z'))
print('per person: min',min(full),'median',np.median(full),'max',max(full))
def cells(k):
    C=[]
    for p,f in L.items():
        S={}
        for n in sorted(f,key=lambda n:H(p,n)): S.setdefault((n[3],n[2],n[4]),n) if len(n)==6 else None
        ok=sorted((c for c in ((w,d) for w in 'abiw' for d in '123456789z') if all((l,)+c in S for l in B)),key=lambda c:H(p,*c)); C+=[(p,S[(l,)+c]) for c in ok[:k] for l in B]
    return C
def order_all(C,x,pair):
    v=np.array([np.mean([(b>a)+.5*(b==a) for q,n in C if q==p and n[3]==pair[0] for a in [x[p,n]] for r,m in C if r==p and m[3]==pair[1] for b in [x[p,m]]]) for p in L]); g=np.random.default_rng(0); m=v[g.integers(len(v),size=(4000,len(v)))].mean(1); return f'{100*v.mean():5.1f} ({100*np.quantile(m,.025):.1f} to {100*np.quantile(m,.975):.1f})'
for k in(12,20):
    C=cells(k); print('\nby cell,',k,'cells per person:',len(C),'recordings; all pairs of one person:',k*k)
    for pair in('bp','dt'):
        for pos,name in((0,'first word'),(1,'colour'),(2,'word before'),(4,'digit after')):
            x={}
            for p in L:
                c=defaultdict(lambda:[.5,.5])
                for q,n in C:
                    if q!=p and n[3] in pair: c[n[pos]][pair.index(n[3])]+=1
                for q,n in C:
                    if q==p and n[3] in pair: x[p,n]=np.log(c[n[pos]][1]/c[n[pos]][0])
            print('  ',pair,f'{name:12s} {order_all(C,x,pair)}')
    for sd in(0,.05,.1,.15):
        hit=[];rr=[]
        for _ in range(60):
            mu=np.sqrt(2)*norm.ppf(np.clip(g.normal(.72,sd,len(L)),.05,.97)); X=[[np.mean([(g.normal(m,1,k//2)[:,None]>g.normal(0,1,k//2)[None]).mean() for _ in B[:2]]) for m in mu] for h in(0,1)]; X=np.array(X); q=g.integers(len(L),size=(200,len(L))); hit.append(np.quantile([spearmanr(X[0][i],X[1][i])[0] for i in q],.025)>0); rr.append(spearmanr(*X)[0])
        print(f'   true spread between people {100*sd:.0f} points: correlation {np.mean(rr):+.2f}, found {100*np.mean(hit):.0f}%')
