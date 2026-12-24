"""For the plan 'two halves on GRID' (r6/corrector 2080fb8): how long is the letter, what does the donor bring, is the start of the word placed alike for B and P? Names and word times only.
  python -I eval/r7_scout_halves_check.py listing.json alignments.zip"""
import sys,json,zipfile,hashlib,numpy as np
from collections import defaultdict
D=json.load(open(sys.argv[1])); H=lambda *x:hashlib.sha256('|'.join(x).encode()).hexdigest(); z=zipfile.ZipFile(sys.argv[2]); W={x.split('/')[-1][:-6]:x for x in z.namelist() if x.endswith('.align') and 'MACOSX' not in x}
C={}
for p,v in D.items():
    by=defaultdict(lambda:defaultdict(list))
    for f in v:
        n=f[0]
        if len(n)==6 and n[3] in 'bpdt': by[n[2]+n[4]][n[3]].append(n)
    C[p]={c:{l:min(q,key=lambda n:H(p,n)) for l,q in by[c].items()} for c in sorted((c for c,q in by.items() if len(q)==4),key=lambda c:H('grid-cell',p,c))[:20]}
def T(n): r=[l.split() for l in z.read(W[n]).decode().splitlines()]; return [(int(a)/1000,int(b)/1000,w) for a,b,w in r]
R=[]
for p,c in C.items():
    for k,q in c.items():
        for l,n in q.items():
            t=T(n); w=[x for x in t if x[2] not in('sil','sp')]; o=min((d for d in c if d!=k),key=lambda d:H('donor',f'{p}_{n}',d)); R.append((p,l,w[3][1]-w[3][0],w[3][0]-w[2][1],o[1]==k[1],o[0]==k[0],any(d!=k and d[1]==k[1] for d in c),any(d!=k and d[0]==k[0] for d in c)))
print(len(R),'clips'); 
for l in 'bpdt':
    q=np.array([r[2] for r in R if r[1]==l]); g=np.array([r[3] for r in R if r[1]==l]); print(l.upper(),'length in pictures: median %.1f (10%% %.1f, 90%% %.1f); letter over before picture 9 after frame 0 (start + 1 picture): %.0f%%; before picture 7: %.0f%%; silence marked before it: %.0f%%, mean %.2f pictures'%(np.median(q),*np.quantile(q,[.1,.9]),100*np.mean(q<9),100*np.mean(q<7),100*np.mean(g>0),g.mean()))
for a,b in('bp','dt'):
    d=np.array([np.mean([r[3] for r in R if r[0]==p and r[1]==b])-np.mean([r[3] for r in R if r[0]==p and r[1]==a]) for p in C]); print(a,b,'difference of that silence over people %.2f +- %.2f pictures'%(d.mean(),1.96*d.std(ddof=1)/len(d)**.5))
A=np.array([r[4:] for r in R],float).mean(0)*100; print('donor as planned has the same digit after %.0f%%, the same word before %.0f%%; another cell with the same digit exists for %.0f%%, with the same word before for %.0f%%'%tuple(A))
