"""Why does seeing the past explain the video better and read worse? Frame by frame on tuning people, word states only:
gain    = log p(frame | past, state) of the model with the past - log p(frame | state) of the one without, at the true state (from each model's own alignment to the text)
common  = the part of that gain which is the same for all states (gain of the average state, log-mean-exp)
points  = log p(frame | true state) - log-mean-exp over all states: how far one frame points to the true sound; its gain is gain - common.
  python eval/r7_generative_past.py w0_s0 base_s0"""
import sys, os, json
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
import r7_grid as G, r7_generative as R, r7_generative_train as TR


def frames(run, rs):
    d = torch.load(f'{TR.OUT}/{run}.pt', weights_only=False); c = d['cfg']; TR.CFG.update(dim=c['dim'], kind=c['kind']); m = TR.build(c); m.load_state_dict(d['model']); m.eval(); out = []; W = m.g.n_word_states
    for r in rs:
        x = TR.x_of(r, c['dim'])[None]; i = m.g.states(r['text'])
        with torch.no_grad(): h = m.state_vectors(); init, A, final = m.arcs(h, x.new_zeros(len(m.g.words))); e = m.emissions(x, h[None], torch.zeros(1, m.nz))
        v = e[:, :, i].clone().requires_grad_(True); R.forward(init[i][None], A[i][:, i][None], final[i][None], v, torch.tensor([x.shape[1]])).sum().backward()
        g = v.grad[0]; w = i < W; true = (g[:, w] * e[0][:, i[w]]).sum(1) / g[:, w].sum(1).clamp(min=1e-9); mean = torch.logsumexp(e[0][:, :W], 1) - np.log(W)
        out.append(torch.stack([true, mean, g[:, w].sum(1)], 1))
    return torch.cat(out)


if __name__ == '__main__':
    torch.set_num_threads(1); rs = [r for s in G.people('tune') for r in G.items(s, 'test')][::3]; a, b = (frames(x, rs) for x in sys.argv[1:3]); k = (a[:, 2] > .5) & (b[:, 2] > .5); a, b = a[k], b[k]
    gain, common = (b[:, 0] - a[:, 0]).mean(), (b[:, 1] - a[:, 1]).mean(); pa, pb = a[:, 0] - a[:, 1], b[:, 0] - b[:, 1]
    print(json.dumps(dict(test='past', without=sys.argv[1], with_=sys.argv[2], clips=len(rs), frames=int(k.sum()), gain=round(float(gain), 2), common=round(float(common), 2), share_common=round(float(common / gain), 3),
          points_without=round(float(pa.mean()), 2), points_with=round(float(pb.mean()), 2), points_wrong_way_without=round(float((pa < 0).float().mean()), 3), points_wrong_way_with=round(float((pb < 0).float().mean()), 3))))
