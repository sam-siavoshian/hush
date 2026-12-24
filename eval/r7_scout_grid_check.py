"""What else orders B/P and D/T in the 20 cells of r7_alike_grid.md? File names, file sizes and word times only. python -I eval/r7_scout_grid_check.py listing.json alignments.zip"""
import sys,json,zipfile,hashlib,numpy as np
from collections import defaultdict
D=json.load(open(sys.argv[1])); H=lambda *x:hashlib.sha256('|'.join(x).encode()).hexdigest(); SZ={(p,f[0]):f[1] for p,v in D.items() for f in v}; POS={(p,f[0]):i for p,v in D.items() for i,f in enumerate(sorted(v,key=lambda f:f[2]))}
C=[]
for p,v in D.items():
    by=defaultdict(lambda:defaultdict(list))
    for f in sorted(v,key=lambda f:f[0]):
        n=f[0]
        if len(n)==6 and n[3] in 'bpdtmnqusx': by[n[2]+n[4]][n[3]].append(n)
    for c in sorted((c for c,q in by.items() if all(l in q for l in 'bpdt')),key=lambda c:H('grid-cell',p,c))[:20]:
        for l,q in by[c].items(): C.append((p,min(q,key=lambda n:H(p,n))))
z=zipfile.ZipFile(sys.argv[2]); W={x.split('/')[-1][:-6]:x for x in z.namelist() if x.endswith('.align') and 'MACOSX' not in x}; T={}
for p,n in C:
    r=[l.split() for l in z.read(W[n]).decode().splitlines()]; r=[(int(a)/1000,int(b)/1000) for a,b,w in r if w not in('sil','sp')]
    if len(r)==6: T[p,n]=r
print(len(C),'recordings chosen (their text: 5,808);',len(T),'with six word times')
def order(x,pair,key=lambda n:0):
    v=[]
    for p in D:
        a,b=([(key(n),x[q,n]) for q,n in C if q==p and n[3]==l and (q,n) in x] for l in pair); o=[(t>s)+.5*(t==s) for k,s in a for m,t in b if k==m]
        if o: v.append(np.mean(o))
    v=np.array(v); g=np.random.default_rng(0); m=v[g.integers(len(v),size=(4000,len(v)))].mean(1); return f'{100*v.mean():5.1f} ({100*np.quantile(m,.025):.1f} to {100*np.quantile(m,.975):.1f})'
def odds(pos,pair):
    x={}
    for p in D:
        c=defaultdict(lambda:[.5,.5])
        for q,n in C:
            if q!=p and n[3] in pair: c[n[pos]][pair.index(n[3])]+=1
        for q,n in C:
            if q==p and n[3] in pair: x[q,n]=np.log(c[n[pos]][1]/c[n[pos]][0])
    return x
F={'file size':lambda k:SZ[k],'place in the archive by file time':lambda k:POS[k],
 'letter starts at':lambda k:T[k][3][0],'phase of its start in a group of 12 pictures':lambda k:T[k][3][0]%12,'word before: length':lambda k:T[k][2][1]-T[k][2][0],'digit: length':lambda k:T[k][4][1]-T[k][4][0],'speech without the letter':lambda k:T[k][5][1]-T[k][0][0]-T[k][3][1]+T[k][3][0],'letter: length':lambda k:T[k][3][1]-T[k][3][0]}
for pair in('bp','dt'):
    print(pair.upper())
    for name,pos in(('first word',0),('colour',1),('word before',2),('digit after',4),('last word',5)): print(f'   {name:46s}{order(odds(pos,pair),pair)}')
    for name,f in F.items(): print(f'   {name:46s}{order({k:f(k) for k in C if k in T},pair)}')
