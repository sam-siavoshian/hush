"""Word-splice augmentation (docs/research/plan.md H6, the cheap version): cut a speaker's recorded clips at word
boundaries found by a CTC forced alignment with the model's own CTC head, and join words (or short runs of words)
from different clips into new sentences. Used by eval/aug_train.py; numpy only apart from the one encoder pass.
"""
import numpy as np
import torch
import torch.nn.functional as F


def ctc_viterbi(logp, ys, blank=0):
    """Best CTC path of the token sequence ys through logp (T,V) -> per frame the index of the token it emits
    (-1 = blank), or None if the clip has too few frames for the sequence."""
    T, L = len(logp), len(ys)
    S = 2 * L + 1
    ext = np.full(S, blank); ext[1::2] = ys
    lp = logp[:, ext]
    skip = np.zeros(S, bool); skip[3::2] = ext[3::2] != ext[1:-2:2]      # token -> next token without a blank between
    D = np.full(S, -np.inf); D[0] = lp[0, 0]
    if S > 1: D[1] = lp[0, 1]
    bp = np.zeros((T, S), np.int8)
    for t in range(1, T):
        c = np.stack([D, np.r_[-np.inf, D[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, D[:-2]], -np.inf)])
        k = c.argmax(0); bp[t] = k
        D = c[k, np.arange(S)] + lp[t]
    s = S - 1 if S == 1 or D[S - 1] >= D[S - 2] else S - 2
    if not np.isfinite(D[s]):
        return None
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s; s -= bp[t, s]
    return np.where(path % 2 == 1, path // 2, -1)


def word_spans(path, words):
    """Per word: (first, last) frame of its CTC emissions on the path."""
    out, k = [], 0
    for w in words:
        fr = np.flatnonzero((path >= k) & (path < k + len(w)))
        out.append((int(fr[0]), int(fr[-1]))); k += len(w)
    return out


def cuts_from_spans(spans, crops, pos=0.75, still=0):
    """Frame where each word starts: [0, start of word 2, ..., T]. The boundary between two words lies between the
    last CTC emission of one and the first of the next, a share `pos` of the way; with still > 0 it moves to the
    stillest frame (least change from the frame before) within `still` frames of that point."""
    T = len(crops)
    cuts = [0]
    if still:
        x = crops.astype(np.float32)
        motion = np.r_[np.inf, np.abs(x[1:] - x[:-1]).mean((1, 2))]
    for (_, a), (b, _) in zip(spans, spans[1:]):
        c = int(round(a + pos * (b - a)))
        c = min(max(c, a + 1), b)                          # the cut (first frame of the next word) is in (a, b]
        if still:
            cand = np.arange(max(a + 1, c - still), min(b, c + still) + 1)
            c = int(cand[np.argmin(motion[cand] + 1e-3 * np.abs(cand - c))])
        cuts.append(c)
    return cuts + [T]


@torch.no_grad()
def word_cuts(model, crops, words, spans_only=False, **rule):
    """words: one token list per word. -> word start frames [0, ..., T] or None (clip unusable for splicing)."""
    from hush.adapt import to_input
    if not words or any(len(w) == 0 for w in words):
        return None
    dev = next(model.parameters()).device
    was = model.training; model.eval()
    enc, _ = model.encoder(to_input(crops).unsqueeze(0).to(dev), None)
    logp = F.log_softmax(model.ctc.ctc_lo(enc), dim=-1)[0].float().cpu().numpy()
    model.train(was)
    if len(logp) != len(crops):
        return None
    path = ctc_viterbi(logp, [t for w in words for t in w])
    if path is None:
        return None
    spans = word_spans(path, words)
    return spans if spans_only else cuts_from_spans(spans, crops, **rule)


def splice(bank, rng, phrase=1, fade=2):
    """bank: [(crops (T,96,96) uint8, words [[token, ...], ...], cuts)]. Builds one new clip: the opening words of
    one clip, runs of 1..phrase words from random clips, the closing words of another; about as many words as a
    random real clip has. Joins are cross-faded over `fade` frames (0 = hard cut).
    -> (crops uint8, tokens, [(clip index, first word, end word), ...])."""
    def run():
        return int(rng.integers(1, phrase + 1))
    n = len(bank[int(rng.integers(len(bank)))][1])
    a = int(rng.integers(len(bank))); la = min(run(), len(bank[a][1]))
    z = int(rng.integers(len(bank))); lz = min(run(), len(bank[z][1]))
    pieces, count = [(a, 0, la)], la
    while count < n - lz:
        c = int(rng.integers(len(bank))); nw = len(bank[c][1])
        l = min(run(), nw, n - lz - count)
        w0 = int(rng.integers(0, nw - l + 1))
        pieces.append((c, w0, w0 + l)); count += l
    pieces.append((z, len(bank[z][1]) - lz, len(bank[z][1])))
    segs, ys = [], []
    for c, w0, w1 in pieces:
        crops, words, cuts = bank[c]
        segs.append((crops, cuts[w0], cuts[w1]))
        ys += [t for w in words[w0:w1] for t in w]
    out = np.concatenate([c[s:e] for c, s, e in segs]).astype(np.float32)
    h, p = fade // 2, 0
    for (ca, _, ea), (cb, sb, _eb), (_, s0, e0) in zip(segs, segs[1:], segs):
        p += e0 - s0                                       # index in out of the first frame after this join
        for j in range(fade):
            q = p - h + j
            if 0 <= q < len(out):
                w = (j + 1) / (fade + 1)
                out[q] = (1 - w) * ca[min(max(ea - h + j, 0), len(ca) - 1)] + w * cb[min(max(sb - h + j, 0), len(cb) - 1)]
    return np.clip(np.round(out), 0, 255).astype(np.uint8), ys, pieces
