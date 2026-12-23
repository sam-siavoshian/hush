"""Second look for r6_openbench_leakcheck.py, after its `run`: averages each voice (and its faces) over a talk, which finds people that single segments miss.
Voice 0.6 or face 0.5 against a report or sealed speaker: leave the talk out. Prints talks and scores, never who or which part.

  python eval/r6_openbench_leaktalks.py SEGMENTS.tsv
"""
import os,json,sys,numpy as np,collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_openbench_leakcheck import speakers,OUT,unit,segments
S=segments(sys.argv[1]);H={r['k']:r for r in map(json.loads,open(OUT))}
T=collections.defaultdict(list)
for s in S:T[s[0]].append(H[f'{s[1]}|{s[2]:g}'])
P=speakers();F=np.stack([p[0] for p in P.values()]);V=np.stack([p[1] for p in P.values()])
from scipy.cluster.hierarchy import linkage,fcluster
o=[]
for pg,q in T.items():
    q=[r for r in q if 'voice' in r]; X=np.array([unit(r['voice']) for r in q])
    c=fcluster(linkage(X,'average',metric='cosine'),0.6,'distance') if len(q)>1 else [1]
    for g in set(c):
        m=[r for r,k in zip(q,c) if k==g]; v=V@unit(np.mean([r['voice'] for r in m],0)); fc=[r['face'] for r in m if 'face' in r]
        f=F@unit(np.mean(fc,0)) if fc else np.full(len(F),np.nan); i=int(v.argmax()); j=int(np.nanargmax(f)) if fc else i
        o.append((round(float(v[i]),2),round(float(f[i]),2),round(float(f[j]),2),len(m),len(fc),pg.rstrip('/').split('/')[-1]))
o.sort(reverse=True); print('voice, face of that speaker, best face, clips, with face, talk')
for r in o[:16]:print(*r)
print('best face:');[print(*r) for r in sorted(o,key=lambda r:-(r[2] if r[2]==r[2] else -1))[:10]]
n=[r for r in o if r[4]==0];print(len(o),'voices in talks;',len(n),'without any face; their highest voices',[r[0] for r in n[:6]])
