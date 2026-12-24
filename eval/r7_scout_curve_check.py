"""Attack on the curve of r7_idea_people.md (r6/cohort, 123f008), from its printed numbers only.
  python eval/r7_scout_curve_check.py <folder with r7_people_results.log, r6_cohort_counts.json, r6_cohort_clips.json, r6_cohort_webcam.json of that commit>"""
import os,sys; os.chdir(sys.argv[1])
import re,json,numpy as np
from scipy.stats import spearmanr
from scipy.optimize import curve_fit
L=open('r7_people_results.log').read()
B=[(a,int(q),float(x),float(y)) for a,q,x,y in re.findall(r'^(S\d\d) +(\d+)  x ([\d.]+)  y ([\d.]+)',L,re.M)]
U={a:(float(x),float(y)) for a,x,y in re.findall(r'^(\w\d\d) untouched x ([\d.]+)  y ([\d.]+)',L,re.M)}
F={a:(float(o),float(v),float(w)) for a,o,v,w in re.findall(r'^f (\w\d\d) own ([\d.]+) others ([\d.]+) gap \S+ \(\d+ words\) \| wrong none ([\d.]+)',L,re.M) if 'nan' not in v}
g=lambda x,a,b:100/(1+np.exp(a*(x-b)))
fit=lambda P:curve_fit(g,*np.array([(p[2],min(100,p[3])) for p in P]).T,p0=[.6,72],maxfev=20000)[0]
raw=curve_fit(g,*np.array([p[2:] for p in B]).T,p0=[.6,72])[0]
print('raw fit',raw,'capped fit',fit(B))
ps={s:fit([p for p in B if p[0]==s]) for s in('S03','S04','S07')}; print('per blurred person slope, x at 50%',ps)
for s in ps:
  o=fit([p for p in B if p[0]!=s]); k=[p for p in B if p[0]==s]; print('leave out',s,'mean dist %.1f'%np.mean([abs(min(100,p[3])-g(p[2],*o)) for p in k]),'signed %.1f'%np.mean([min(100,p[3])-g(p[2],*o) for p in k]))
ten=list(U); X,Y=np.array([U[s] for s in ten]).T
for n,pp in(('all blurred',raw),*ps.items()):
  d=Y-g(X,*pp); w=[abs(d[i]) for i,s in enumerate(ten) if s in('W01','W02','W03')]; print(n,'W123 %.1f'%np.mean(w),'ten %.1f'%abs(d).mean(),'signed %.1f'%d.mean(),'other seven %.1f'%np.mean([abs(d[i]) for i,s in enumerate(ten) if s not in('W01','W02','W03')]))
good=[i for i,s in enumerate(ten) if s not in('W01','W02','W03')]
print('constant 17 for the seven: %.1f'%abs(Y[good]-np.median(Y[good])).mean())
print('spearman ten',spearmanr(X,Y),'seven',spearmanr(X[good],Y[good]))
FX=np.array([F[s] for s in F]); names=list(F); print('full x, 13:',sorted([(F[s][1],s,F[s][2]) for s in F],reverse=True))
G=[i for i,s in enumerate(names) if s not in('W01','W02','W03')]; print('spearman 13',spearmanr(FX[:,1],FX[:,2]),'ten well read',spearmanr(FX[G,1],FX[G,2]))
print('x in both runs',spearmanr([U[s][0] for s in ten],[F[s][1] for s in ten]),[(s,U[s][0],F[s][1]) for s in ten])
C=json.load(open('r6_cohort_counts.json'))['0.15']; T={c['name']:c['T'] for f in('r6_cohort_clips.json','r6_cohort_webcam.json') for v in json.load(open(f))['speakers'].values() for c in v['clips']}
R={}
for s in F:
  k=C[s]['none']; R[s]=25*sum(v[0] for v in k.values())/sum(T[n] for n in k)
print('words per s',{s:round(r,2) for s,r in R.items()}); r=np.array([R[s] for s in names])
print('rate~wrong',spearmanr(r,FX[:,2]),'rate~x',spearmanr(r,FX[:,1]))
