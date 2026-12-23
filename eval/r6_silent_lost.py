"""Is the true sentence lost by the search (it scores higher than what the beam returned) or by the score (the wrong text really
scores higher)? SSR7000, one model, beam 10; the beam's own formula applied to the true text and to the winner.
  python eval/r6_silent_lost.py --part report"""
import sys, os, json, argparse; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from r6_silent_guided import Guided
from r6_silent_eval import items, clip, OUT
from hush.recognizer import Recognizer
from hush.adapt import Tokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--part', default='report'); ap.add_argument('--grid', default='0,0.1,0.3;1,0.1,0'); ap.add_argument('--other', type=int, default=2000); a = ap.parse_args()
torch.set_num_threads(1); torch.set_grad_enabled(False); rec = Recognizer(device='cpu', beam=10, quantize=False, fast=False); tok = Tokenizer(rec.token_list); m = rec.model; bs = rec.beam_search; lm = bs.scorers['lm']; other = rec.encode(clip(a.other)); plain = bs.scorers['decoder']


@torch.no_grad()
def total(ys, enc, g, c, l):
    """The beam's score of a complete text, step by step with the beam's own scorers."""
    dec = Guided(m.decoder, g, other); s = 0.0; st = [None]; ls = [None]; full = ys + [m.eos]
    for i, t in enumerate(full):
        y = torch.tensor([[m.sos] + ys[:i]]); p, st = dec.batch_score(y, st, enc[None]); s += (1 - c) * float(p[0, t])
        if l: q, ls = lm.batch_score(y, ls, enc[None]); s += l * float(q[0, t])
    lp = F.log_softmax(m.ctc.ctc_lo(enc[None]), -1).transpose(0, 1)
    return s - c * float(F.ctc_loss(lp, torch.tensor([ys]), torch.tensor([len(enc)]), torch.tensor([len(ys)]), reduction='sum'))


from sonispeech_match import losses
prior = [other] + [rec.encode(clip(k)) for k in (1500, 1600, 1700, 1800)]      # five clips outside the labelled ones


def lift(ys, enc):
    """How much better these lips explain the text than other clips do (attention log probability, sum over pieces)."""
    return float(np.mean([losses(m, e, [ys])[0] for e in prior]) - losses(m, enc, [ys])[0])


SAVE = f'{OUT}/lost_{a.part}.json'; R = json.load(open(SAVE)) if os.path.exists(SAVE) else []
for n, t in items(a.part):
    if n in {r['n'] for r in R}: continue
    enc = rec.encode(clip(n)); true = tok(t); row = dict(n=n)
    for g, c, l in [tuple(map(float, x.split(','))) for x in a.grid.split(';')]:
        d = Guided(m.decoder, g, other); bs.scorers['decoder'] = bs.full_scorers['decoder'] = d; bs.weights.update(decoder=1 - c, ctc=c, lm=l)
        h = bs(enc)[0]; win = [int(x) for x in h.yseq[1:]]; win = win[:-1] if win and win[-1] == m.eos else win
        row[f'{g:g},{l:g}'] = (float(h.score), total(win, enc, g, c, l), total(true, enc, g, c, l), len(win), len(true), lift(win, enc) if win else 0.0, lift(true, enc))
    R.append(row); json.dump(R, open(f'{OUT}/lost_{a.part}.json', 'w'))
for k in list(R[0])[1:]:
    x = np.array([r[k] for r in R]); print(f'guide,lm {k}: {len(x)} clips; my formula minus the beam score, largest gap {np.abs(x[:, 0] - x[:, 1]).max():.2f}; true text scores HIGHER than the winner (lost by the search) in {100 * np.mean(x[:, 2] > x[:, 1]):.0f}%; '
          f'winner minus truth, median {np.median(x[:, 1] - x[:, 2]):.1f} (middle half {np.percentile(x[:, 1] - x[:, 2], 25):.1f} to {np.percentile(x[:, 1] - x[:, 2], 75):.1f}); per piece winner {np.mean(x[:, 1] / (x[:, 3] + 1)):.2f}, truth {np.mean(x[:, 2] / (x[:, 4] + 1)):.2f}', flush=True)
    print(f'  lift over other clips: truth {np.mean(x[:, 6]):.1f}, winner {np.mean(x[:, 5]):.1f}; truth higher in {100 * np.mean(x[:, 6] > x[:, 5]):.0f}%; per piece truth {np.mean(x[:, 6] / (x[:, 4] + 1)):.2f}, winner {np.mean(x[:, 5] / (x[:, 3] + 1)):.2f}, truth higher per piece in {100 * np.mean(x[:, 6] / (x[:, 4] + 1) > x[:, 5] / (x[:, 3] + 1)):.0f}%', flush=True)
