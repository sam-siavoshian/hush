"""Looking inside a trained generative reader, on tuning people.  python eval/r7_generative_look.py base_s0 [clips]
samples: it draws features for sentences and reads them back (what it would get wrong if the world were as it believes).
bits:    how far apart the true sentence and the best wrong word are, on real clips and on its own samples."""
import sys, os, json
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
import r7_grid as G, r7_generative_train as TR

torch.set_num_threads(1); run = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
d = torch.load(f'{TR.OUT}/{run}.pt', weights_only=False); c = d['cfg']; TR.CFG.update(dim=c['dim'], kind=c['kind']); m = TR.build(c); m.load_state_dict(d['model']); m.eval()
real = [r for s in G.people('tune') for r in G.items(s, 'test')]; real = real[::len(real) // n][:n]; g = torch.Generator().manual_seed(0); z = torch.zeros(1, m.nz); res = {}
def look(xs):
    err, sure, nll, fr = [], [], 0., 0
    for x, t in xs:
        T = torch.tensor([len(x)]); h, p = m.read(x[None], T, z); err.append([a != b for a, b in zip(h[0], t)])
        sure.append([float(torch.log2(p[0][m.g.word_at[i, w]] + 1e-30)) for i, w in enumerate(t)])
        with torch.no_grad(): nll += float(m.loglik(x[None], T, [t], z)); fr += len(x)
    return dict(wrong=round(100 * np.mean(err), 1), bits_true_word=round(float(np.mean(sure)), 2), nats_a_frame=round(nll / fr, 2), frames=round(fr / len(xs), 1))
res['real'] = look([(TR.x_of(r, c['dim']), r['text']) for r in real]); res['own samples, z = 0'] = look([(m.sample(r['text'], z, g), r['text']) for r in real])
print(run, json.dumps(res))
