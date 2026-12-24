"""What do the donors of the grafting test (r7_alike.md, third question) bring besides the letter? From the codes alone, numbers only.
  python -I eval/r7_scout_donors.py json.zip"""
import sys,json,zipfile,numpy as np
from collections import Counter,defaultdict
R=[]
z=zipfile.ZipFile(sys.argv[1])
for n in z.namelist():
    if n.endswith('.json') and 'MACOSX' not in n:
        R+=[(r['SPKR'],r['COND'],r['UTTERANCE'],int(r['BLOCK'])*1000+int(r['INDEX'])*10+int(r['SUBINDEX'])) for r in json.loads(z.read(n)) if r['STATUS']=='CORRECT' and r['UTTERANCE'][3] in 'bpdt']
print(len(R),'recordings')
O=dict(b='p',p='b',d='t',t='d')
for pos,name in((0,'first word'),(1,'colour'),(2,'word before'),(4,'digit after'),(5,'last word')):
    print(name); [print('  ',l,sum(1 for r in R if r[2][3]==l),dict(sorted(Counter(r[2][pos] for r in R if r[2][3]==l).items()))) for l in 'bpdt']
G=defaultdict(list); [G[r[:2]].append(r) for r in R]
for fam in('bp','dt'):
  a={k:[] for k in('same','partner')}; T={k:[] for k in a}
  for r in R:
    if r[2][3] not in fam: continue
    for k,l in(('same',r[2][3]),('partner',O[r[2][3]])):
        q=[o for o in G[r[:2]] if o is not r and o[2][3]==l]
        if q: a[k].append([np.mean([o[2][p]==r[2][p] for o in q]) for p in(0,1,2,4,5)]); T[k].append(np.mean([abs(o[3]-r[3]) for o in q]))
  for k in a: print(fam,k,'share of donors with the same: first word, colour, word before, digit after, last',np.round(100*np.mean(a[k],0),1),'distance in session',round(np.mean(T[k])))
