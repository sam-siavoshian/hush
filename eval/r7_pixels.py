"""Round 7: steps on the pixel numbers of r7_grid.py that take a person's looks out and need no text, for either reader. Statistics from the training people only.
  from eval import r7_pixels as P;  P.feats(id, 64, 'pxclip')            # (frames, 64) float32
pxclip    the 64 numbers minus their mean over the clip, each divided by its spread around the clip means
pxwhite   128 numbers minus their mean over the clip, then a new PCA with whitening: 64 directions of what moves inside a clip
pxmotion  the first half of the numbers from pxwhite, the other half the same step on the motion x[t+2] - x[t-2] (the same 5 frames the network's first layer sees)
A clip's mean needs the whole clip, as the app has it when it reads."""
import os, functools
import numpy as np
try: from eval import r7_grid as G
except ImportError: import r7_grid as G

KINDS = ('pxclip', 'pxwhite', 'pxmotion')


def centred(x):
    return x - x.mean(0)


def motion(x, d=2):
    """x[t+d] - x[t-d]; at the ends the first and last frame stand in."""
    p = np.concatenate([np.repeat(x[:1], d, 0), x, np.repeat(x[-1:], d, 0)]); return p[2 * d:] - p[:-2 * d]


def whitener(C):
    """Columns that turn numbers with covariance C into uncorrelated ones of spread 1, the largest directions first."""
    w, V = np.linalg.eigh(C); o = np.argsort(-w); w, V = w[o], V[:, o]; return V * np.sign(V[np.abs(V).argmax(0), range(len(w))]) / np.sqrt(np.maximum(w, 1e-12))


@functools.lru_cache(1)
def stats():
    f = f'{G.OUT}/pixels_inside.npz'
    if not os.path.exists(f):
        n, A, B = 0, 0., 0.
        for s in G.people('train'):
            for r in G.items(s): x = centred(G.feats(r['id'], 128, 'pixels').astype(np.float64)); m = centred(motion(x)); n += len(x); A = A + x.T @ x; B = B + m.T @ m
        np.savez(f + '.tmp.npz', still=A / n, moving=B / n); os.replace(f + '.tmp.npz', f)
    z = np.load(f); return np.sqrt(np.diag(z['still'])), whitener(z['still']), whitener(z['moving'])


def feats(id, dim, kind):
    x = centred(G.feats(id, 128, 'pixels').astype(np.float64)); sd, W, M = stats()
    if kind == 'pxclip': return (x[:, :dim] / sd[:dim]).astype(np.float32)
    if kind == 'pxwhite': return (x @ W[:, :dim]).astype(np.float32)
    h = dim // 2; return np.concatenate([x @ W[:, :h], centred(motion(x)) @ M[:, :dim - h]], 1).astype(np.float32)
