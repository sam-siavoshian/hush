"""Round 7: do two machines start from the same thing? Prints check sums of data, features, chosen recordings, first weights and first output (R7_KIND=pixels R7_STEP=pxclip R7_OPP=...). No results."""
import sys,hashlib,json,platform; sys.path[:0]=['eval','.']
import numpy as np, torch, r7_grid as G, r7_pixels as P
torch.set_num_threads(1); h=lambda b: hashlib.sha256(b).hexdigest()[:12]
from r7_opponents_run import *
c=json.load(open(f'{OUT}/a/best.txt')); I=[r for s in G.people('tune') for r in G.items(s,'test')]
print('torch',torch.__version__,'numpy',np.__version__,'python',platform.python_version(),torch.backends.cpu.get_cpu_capability(),[l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l][0])
x=hashlib.sha256(); [x.update(np.load(f'{G.OUT}/crops/{r["id"]}.npy').tobytes()) for s in G.people('train') for r in G.items(s)]; print('crops',x.hexdigest()[:12])
z=np.load(f'{G.OUT}/pca_pixels.npz'); print('pca',h(z['mean'].tobytes()),h(z['V'].tobytes())); f=np.concatenate([P.feats(r['id'],64,'pxclip') for r in I]); print('features',h(f.tobytes()),h(np.round(f,3).tobytes()),repr(float(np.abs(f.astype(np.float64)).sum())))
import r7_opponents_rule as B
print('recordings',h(' '.join(r['id'] for r in B.chosen('main',0,'none')).encode()))
torch.manual_seed(0); g=O.Grammar(c['units']); m=build(c,g).eval(); print('start',h(b''.join(p.detach().numpy().tobytes() for p in m.parameters())))
with torch.no_grad(): y=m(torch.from_numpy(P.feats(I[0]['id'],64,'pxclip'))[None]); print('first output',h(y.numpy().tobytes()),float(y.double().sum()))
