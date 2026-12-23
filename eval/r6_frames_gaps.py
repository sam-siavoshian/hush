"""One number for how badly a camera's timing hurts: total time / sum of squared gaps between new pictures. For a steady
camera this is its frame rate; a freeze or a run of lost frames pulls it down the way it raises the word error rate.
Prints, per simulated camera, the plain rates (median gap, mean) beside that number and the measured change in WER.
  python eval/r6_frames_gaps.py --part dev"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_frames_lib import *
CAMS = 'h0 r24:0 r22.5:0 r20:0 r20:.5 r17.5:0 r15:0 r12.5:0 r10:0 jp0 jh0 w30:.25 d30:.25 w30:z d30:z w30:.5 d30:.5'.split()


def times(c, name):
    """times (s) at which this camera brought a new picture during the sentence (the same random draws as stream())"""
    n = len(seg(c['seg'])['full']); T = n / RATE
    if name[0] == 'h': t = np.arange(0, n, 2) / RATE
    elif name[0] == 'r': t = np.arange(0, T, 1 / float(name[1:].split(':')[0]))
    elif name[0] == 'j':
        rng = np.random.default_rng(c['k0']); ix = np.arange(0, n, 1 if name[1] == 'p' else 2); t = ix[rng.random(len(ix)) > .1] / RATE
    else:
        q = name.split(':')[1]; g = np.arange(0, n, 2); rng = np.random.default_rng(c['k0'])
        new = (np.arange(len(g)) + rng.integers(30)) % 30 >= 6 if q == 'z' else rng.random(len(g)) >= float(q); new[0] = True; t = g[new] / RATE
    return t[(t >= c['k0'] / 25 - .02) & (t <= c['k1'] / 25 + .02)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part', default='dev'); ap.add_argument('--base', nargs='+', default=['p0', 'p.5']); a = ap.parse_args()
    C = {f"{c['seg']}_{c['k0']}": c for c in map(json.loads, open(f'{D}/meta/{a.part}.jsonl'))}
    R = lambda v: {(r := json.loads(l))['key']: r for l in open(f'{D}/hyp/{a.part}/v:{v}.jsonl')}
    B = [R(v) for v in a.base]; K = sorted(set(C).intersection(*B)); n = [B[0][k]['n'] for k in K]; spk = [B[0][k]['spk'] for k in K]; b = np.mean([[r[k]['err'] for k in K] for r in B], 0)
    print(f"{a.part}: {len(K)} sentences, {sum(n)} words, {len(set(spk))} speakers; 60 fps source at 25 fps: {100 * b.sum() / sum(n):.1f}% WER (mean of {len(B)} phases)"); X = []
    print('camera      median  mean  steady-equivalent fps   WER change [95% sentences] [95% speakers]')
    for v in CAMS:
        if not os.path.exists(f'{D}/hyp/{a.part}/v:{v}.jsonl'): continue
        r = R(v); g = [np.diff(times(C[k], v)) for k in K]; med = np.mean([1 / np.median(x) for x in g]); g = np.concatenate(g); e = [r[k]['err'] for k in K]; d = boot(e, b, n); s = boot(e, b, n, spk)
        m = [med, len(g) / g.sum(), g.sum() / (g ** 2).sum()]; X.append((*m, d[0])); print(f'{v:10s} {m[0]:6.1f} {m[1]:6.1f} {m[2]:8.1f}            {d[0]:+5.1f} [{d[1]:+.1f},{d[2]:+.1f}] [{s[1]:+.1f},{s[2]:+.1f}]')
    X = np.array(X); rk = lambda x: np.array([(x < v - .05).sum() + ((abs(x - v) <= .05).sum() - 1) / 2 for v in x])  # equal rates share a rank
    for i, t in enumerate(('median', 'mean', 'steady-equivalent')): print(f'rank correlation of {t} fps with the change: {np.corrcoef(rk(X[:, i]), rk(X[:, 3]))[0, 1]:+.2f}; linear, of its inverse: {np.corrcoef(1 / X[:, i], X[:, 3])[0, 1]:+.2f}')
