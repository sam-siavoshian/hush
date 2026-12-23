"""Do the silent lips carry the words, or does sentence length do the matching? Every SSR7000 clip with known text (128)
against every known text. Score = attention loss of the text given the clip, minus that text's mean loss over the other
clips (so easy texts do not win). Then again only among texts with the same number of word pieces: length cannot help.
  python eval/r6_silent_retrieval.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F, multiprocessing as mp
import r6_silent_ssr as S
from r6_silent_eval import items
P = items('all')


def init():
    global rec, Y; torch.set_num_threads(1)
    from hush.recognizer import Recognizer
    from hush.adapt import Tokenizer
    rec = Recognizer(device='cpu', beam=1, fast=False); tok = Tokenizer(rec.token_list); Y = [tok(t) for _, t in P]


@torch.no_grad()
def job(i):
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    m = rec.model; enc = rec.encode(S.crops(f'{S.ROOT}/timit/timit-{P[i][0]}.mp4', 0.31, 2.0, trim=1)); out = np.zeros(len(P))
    for a in range(0, len(P), 32):
        ys = Y[a:a + 32]; L = max(map(len, ys)) + 1; x = torch.full((len(ys), L), m.eos); y = torch.full((len(ys), L), -1); x[:, 0] = m.sos
        for k, s in enumerate(ys): x[k, 1:len(s) + 1] = torch.tensor(s); y[k, :len(s)] = torch.tensor(s); y[k, len(s)] = m.eos
        mask = target_mask(x, -1)
        p, _ = m.decoder(x, mask, enc[None].expand(len(ys), -1, -1), None)
        out[a:a + 32] = F.cross_entropy(p.transpose(1, 2), y, ignore_index=-1, reduction='none').sum(1).numpy()
    return out, [len(s) for s in Y]


if __name__ == '__main__':
    with mp.Pool(4, init) as p: R = p.map(job, range(len(P)), chunksize=2)
    M = np.stack([r[0] for r in R]); n = np.array(R[0][1]); np.save('/home/user/data/ssr7000/out/retrieval.npy', M)
    N = len(P); base = (M.sum(0) - np.diag(M)) / (N - 1); D = M - base; r = np.array([(D[i] < D[i, i]).sum() for i in range(N)])
    print(f'all {N} texts: right one first {100 * (r == 0).mean():.0f}% (chance {100 / N:.1f}%), in the first 5 {100 * (r < 5).mean():.0f}%, median rank {np.median(r) + 1:.0f}')
    hit = ch = c = 0
    for i in range(N):
        k = np.nonzero(n == n[i])[0]
        if len(k) > 1: hit += D[i, i] <= D[i, k].min(); ch += 1 / len(k); c += 1
    print(f'only texts with exactly the same number of pieces: right one first {100 * hit / c:.0f}% of {c} clips (chance {100 * ch / c:.0f}%, {c / ch:.0f} candidates on average, harmonic)')
