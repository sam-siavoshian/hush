"""The app's own classes (Recognizer.fusion, hush.fusion.ContextReader) on cached encoder outputs: same sentences as the experiment's
search? seconds per sentence and memory of the plain search, plain search + re-ranking of 10, and the search with context.
  lane.sh long .venv/bin/python eval/r6_fusion_app.py B 40 run_B_<name>.jsonl"""
import sys, os, time, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hush      # before PyTorch: waiting threads sleep, as in the app
from eval.r6_fusion_lib import *
from hush.fusion import ContextReader, Fusion
from hush.llm import NBestRescorer
os.environ['HF_HUB_OFFLINE'] = '1'
split, n = sys.argv[1], int(sys.argv[2]); run = {x['i']: x for x in map(json.loads, open(f'{R}/{sys.argv[3]}'))} if len(sys.argv) > 3 else {}
settings = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
rss = lambda: int(next(l for l in open('/proc/self/status') if l.startswith('VmRSS')).split()[1]) / 1e6
def pss(): return int(next(l for l in open('/proc/self/smaps_rollup') if l.startswith('Pss:')).split()[1]) / 1e6
enc = encodings(split); ctxs = json.load(open(CTX)); rec = load_recognizer(); rec.depth = 8.0; rec.beam_search.weights['lm'] = 0.15; m = [pss()]
rs = NBestRescorer(verbose=False); m.append(pss()); reader = ContextReader(rs.lm, rs.tok, rec, **settings); m.append(pss())
print('GB after lip decoders, + LLM, + reader:', [round(x, 2) for x in m], 'LLM dtype', rs.dtype, 'threads', torch.get_num_threads(), flush=True)
calls, stop, marks = [], [], []
for name in ('fits', 'step'):       # when each step of the second look began and ended, seconds
    def timed(self, *a, _f=getattr(Fusion, name)):
        t = time.perf_counter()
        try: return _f(self, *a)
        finally: marks.append((round(t, 3), round(time.perf_counter(), 3)))
    setattr(Fusion, name, timed)
T = dict(plain=[], rerank=[], read=[], context=[]); same = tot = used = 0
ids = [i for i in SPLIT_IDS[split] if ctxs[str(i)].get('b')]; ids = ids[::max(1, len(ids) // n)][:n]
for k, i in enumerate(ids):
    rec.timing = {}; e = tuple(x.clone() for x in enc[i]); c = ctxs[str(i)]['b']
    def plain(): t = time.time(); nb = rec.decode(e, 10); T['plain'].append(time.time() - t); return nb
    def fused():
        t = time.time(); reader.prime(c); T['read'].append(time.time() - t)
        marks.clear(); t = time.time(); f0 = reader.tree.n_forward; rec.fusion = reader.fusion(c); nb = rec.decode(e, 10); rec.fusion = None; T['context'].append(time.time() - t); stop.append('context stopped' in rec.timing); calls.append(reader.tree.n_forward - f0 if 'context' in nb[0]['scores'] else 0); return nb
    a, b = (plain(), fused()) if k % 2 else (fused(), plain())[::-1]      # alternate the order
    if os.environ.get('MARKS'): append(os.environ['MARKS'], dict(i=i, n=a[0]['ntok'], words=len(a[0]['text'].split()), plain=T['plain'][-1], total=T['context'][-1], marks=[(round(x - marks[0][0], 3), round(y - marks[0][0], 3)) for x, y in marks]))
    rs.prime(c); t = time.time(); r = rs.rerank([dict(h) for h in a], c); T['rerank'].append(time.time() - t)
    u = 'context' in b[0]['scores']; used += u; want = (run[i]['nbest'][0]['text'] if u else a[0]['text']) if i in run else None
    tot += want is not None; same += want == b[0]['text']; T.setdefault('context, used' if u else 'context, not used', []).append(T['context'][-1])
    print(i, {x: round(v[-1], 2) for x, v in T.items()}, 'used' if u else 'stopped' if stop[-1] else '', 'same' if want == b[0]['text'] else '', flush=True)
print('LLM calls per sentence, where used:', round(float(np.mean([c for c in calls if c] or [0])), 1), '; settings', sys.argv[4:]); print('mean s:', {x: round(float(np.mean(v[2:])), 2) for x, v in T.items()}, 'median', {x: round(float(np.median(v[2:])), 2) for x, v in T.items()}, f'slowest with context {max(T["context"]):.2f}; context used {used}, stopped {sum(stop)}; same sentence as the experiment {same}/{tot}; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB', 'load', os.getloadavg()[0])
