"""Statistics of n-best lists against the truth, the same for real decodes and for the synthetic channel, so the
channel can be fitted to reality and checked (r6/corrector).

    stats([(truth, [cand1, cand2, ...]), ...]) -> dict
"""
import numpy as np


def align(r, h):
    """Word-level Levenshtein alignment -> list of (ref word or None, hyp word or None)."""
    n, m = len(r), len(h)
    D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            out.append((r[i - 1], h[j - 1])); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            out.append((r[i - 1], None)); i -= 1
        else:
            out.append((None, h[j - 1])); j -= 1
    return out[::-1]


def errors(r, h):
    return sum(a != b for a, b in align(r.split(), h.split()))


def regions(r, h):
    """Maximal runs of non-matching alignment pairs -> list of (ref words, hyp words)."""
    out, cur = [], None
    for a, b in align(r.split(), h.split()):
        if a == b:
            if cur: out.append(cur); cur = None
        else:
            cur = cur or ([], [])
            if a: cur[0].append(a)
            if b: cur[1].append(b)
    if cur: out.append(cur)
    return out


def stats(pairs, vis=None):
    """pairs: [(truth, [candidates best first])]. vis: optional function word -> mouth-shape string."""
    nref = sum(len(t.split()) for t, _ in pairs)
    e1 = [errors(t, c[0]) for t, c in pairs]
    eo = [min(errors(t, x) for x in c[:10]) for t, c in pairs]
    sw = np.array([e / max(1, len(t.split())) for e, (t, _) in zip(e1, pairs)])
    reg = [g for t, c in pairs for g in regions(t, c[0])]
    single = [g for g in reg if len(g[0]) == 1 and len(g[1]) == 1]
    werr = sum(max(len(a), len(b)) for a, b in reg)
    phrase_err = sum(max(len(a), len(b)) for a, b in reg if not (len(a) == 1 and len(b) == 1))
    div = [np.mean([errors(c[0], x) / max(1, len(c[0].split())) for x in c[1:10]]) for _, c in pairs if len(c) > 1]
    nslot = [len({tuple(x.split()) for x in c[:10]}) for _, c in pairs]
    lenr = np.mean([len(c[0].split()) / max(1, len(t.split())) for t, c in pairs])
    out = dict(n=len(pairs), words=nref, wer=sum(e1) / nref, oracle10=sum(eo) / nref,
               exact=float(np.mean(sw == 0)), bad50=float(np.mean(sw > 0.5)),
               phrase_share=phrase_err / max(1, werr), single_sub_share=len(single) / max(1, len(reg)),
               regions_per_wrong_sent=len(reg) / max(1, int(np.sum(sw > 0))),
               div_mean_wer_vs_top=float(np.mean(div)) if div else 0.0, distinct10=float(np.mean(nslot)), len_ratio=float(lenr))
    if vis:
        hom = [vis(a[0]) == vis(b[0]) for a, b in single if vis(a[0]) and vis(b[0])]
        out['homophene_of_single_subs'] = float(np.mean(hom)) if hom else 0.0
    return out
