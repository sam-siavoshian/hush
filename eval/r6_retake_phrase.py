"""Repeat only the doubtful words. The second take t1 is cut to the reference words that cover every error of the first
guess (CTC alignment of t1 to the known text, MARGIN seconds more on each side) and read with the rest of the first
guess fixed left and right (r6_retake_joint.decode_phrase).

  python eval/r6_retake_phrase.py cremad --procs 4 [--limit N] [--half tune]
  python eval/r6_retake_phrase.py cremad --report [--half report]

Per group with a wrong first guess, for the span 'err' (just the wrong words) and 'ctx' (one more word on each side):
  alone     the clip read as a sentence of its own, put in the place the user marked
  joint     both takes, fixed words left and right (weight 1); joint0.5, joint2: other weights of the repeat
  auto      as joint, but the place is found, not marked: every span of the first guess is tried
"""
import time, argparse, subprocess
from r6_retake_lib import *
import r6_retake_joint as retake
from hush import wordnet

MARGIN = 0.2


def ctc_words(rec, e, text):
    """[(first frame, end frame)] of every word: Viterbi path of the text through model 1's CTC output."""
    words = text.split(); toks, owner = [], []
    for i, w in enumerate(words):
        t = tokens(rec, w); toks += t; owner += [i] * len(t)
    lp = rec.model.ctc.log_softmax(e.unsqueeze(0))[0].numpy(); T, S = len(lp), 2 * len(toks) + 1
    seq = [0] * S; seq[1::2] = toks
    d = np.full((T, S), -np.inf); bp = np.zeros((T, S), int); d[0, 0], d[0, 1] = lp[0, 0], lp[0, seq[1]]
    for t in range(1, T):
        for s in range(S):
            c = [d[t - 1, s], d[t - 1, s - 1] if s else -np.inf, d[t - 1, s - 2] if s > 1 and s % 2 and seq[s] != seq[s - 2] else -np.inf]
            k = int(np.argmax(c)); d[t, s] = c[k] + lp[t, seq[s]]; bp[t, s] = k
    s = S - 1 if d[-1, S - 1] >= d[-1, S - 2] else S - 2; first, last = {}, {}
    for t in range(T - 1, -1, -1):
        if s % 2:
            w = owner[s // 2]; first[w] = t; last.setdefault(w, t)
        s -= bp[t, s]
    return [(first.get(i, 0), last.get(i, T - 1) + 1) for i in range(len(words))]


def spans(ref, hyp):
    """Smallest range of reference words that covers every error, and the range of first-guess words it replaces."""
    p = wordnet.align(ref, hyp); bad = [k for k, (i, j) in enumerate(p) if i is None or j is None or ref[i] != hyp[j]]
    a, b = bad[0], bad[-1] + 1
    while a > 0 and all(i is None for i, _ in p[a:b]): a -= 1          # an extra word: take a neighbour along
    while b < len(p) and all(i is None for i, _ in p[a:b]): b += 1
    def rng(a, b, col):
        x = [q[col] for q in p[a:b] if q[col] is not None]
        n = sum(q[col] is not None for q in p[:a]); return (x[0], x[-1] + 1) if x else (n, n)
    out = {'err': (rng(a, b, 0), rng(a, b, 1))}
    a2, b2 = max(0, a - 1), min(len(p), b + 1)
    out['ctx'] = (rng(a2, b2, 0), rng(a2, b2, 1)); return out


def offered(nbest, hyp, a, b):
    """What the first take's other readings have in place of first-guess words a..b."""
    out = []
    for h in nbest[1:]:
        w = h['text'].split(); al = wordnet.align(hyp, w); got, pos = [], 0
        for i, j in al:
            if i is not None: pos = i
            if j is not None and (a <= i < b if i is not None else a <= pos < b - 1): got.append(w[j])
        out.append(' '.join(got))
    return [x for x in dict.fromkeys(out) if x]


def auto(rec, E0, ep, hyp, tok, alone, top=40):
    """Where does the repeat belong? Each reading of the repeat against each span of the first guess: the closest
    pairs by spelling are scored in the whole sentence. Returns the best text and its span."""
    c = []
    for h in alone[:8]:
        x = h['text']; k = len(x.split())
        for i in range(len(hyp)):
            for j in range(i + 1, min(len(hyp), i + k + 2) + 1):
                if abs(j - i - k) <= 2: c.append((wordnet._char_dist(x, ' '.join(hyp[i:j])) / max(len(x), 1), i, j, x))
        c += []
    c = sorted(c)[:top]
    if not c: return ' '.join(hyp), None
    # the first guess's own words at that place are a reading too
    c = list(dict.fromkeys([(i, j, x) for _, i, j, x in c] + [(i, j, ' '.join(hyp[i:j])) for _, i, j, _ in c]))
    tx = [' '.join(hyp[:i] + x.split() + hyp[j:]) for i, j, x in c]
    a, lm = retake.score(rec, [tok(t) for t in tx], E0, lm=True); r = retake.score(rec, [tok(x) for _, _, x in c], ep)
    k = int(np.argmax([p + LM * q + s for p, q, s in zip(a, lm, r)])); return tx[k], c[k][:2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--part', type=int, default=-1)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--half', default=''); ap.add_argument('--report', action='store_true')
    ap.add_argument('--margin', type=float, default=MARGIN); a = ap.parse_args()
    if a.report: return report(a)
    if a.part < 0:
        ps = [subprocess.Popen([sys.executable, *sys.argv, '--part', str(i)]) for i in range(a.procs)]
        sys.exit(max(p.wait() for p in ps))
    from r6_retake_stats import load
    from eval.selfadapt_lib import _mmap_load
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    rec, _ = load_decoders(20); _mmap_load()
    full = Recognizer(beam=5, second_model=SECOND_MODEL); full.beam_search = full.model.decoder = full.model2.decoder = None
    tag = '' if a.margin == MARGIN else f'_m{a.margin:g}'
    D = load(a.dataset); have = {json.loads(l)['id'] for f in glob.glob(f'{OUT}/dec/phrase{tag}_{a.dataset}.*.jsonl') for l in open(f)}
    G = [g for g in groups(a.dataset) if 'one0' in D.get(g['id'], {}).get('arms', {}) and (not a.half or half(g['person']) == a.half)]
    G = [g for g in G if D[g['id']]['arms']['one0']['nbest'][0]['text'] not in ('', g['ref'])][:a.limit or None]
    tok = lambda t: tokens(rec, t)
    with open(f'{OUT}/dec/phrase{tag}_{a.dataset}.{a.part}.jsonl', 'a') as f:
        for g in G[a.part::a.procs]:
            if g['id'] in have: continue
            nb = D[g['id']]['arms']['one0']['nbest']; hyp, ref = nb[0]['text'].split(), g['ref'].split()
            E0, E1 = (enc(a.dataset, t) for t in g['takes'][:2]); crops = np.load(f"{OUT}/{a.dataset}/{g['takes'][1]}.npy")
            W1 = ctc_words(rec, E1[0], g['ref']); r = dict(id=g['id'], person=g['person'], ref=g['ref'], first=nb[0]['text'], sent_s=len(crops) / 25)
            for name, ((i, j), (p, q)) in spans(ref, hyp).items():
                m = round(a.margin * 25); s, e = max(0, W1[i][0] - m), min(len(crops), W1[j - 1][1] + m)
                s = max(0, min(s, e - 12)); clip = crops[s:e]
                ep = tuple(x.clone() for x in full.encode(clip)); left, right = ' '.join(hyp[:p]), ' '.join(hyp[q:])
                alone = rec.decode(ep, nbest=20); ex = offered(nb, hyp, p, q) + [' '.join(hyp[p:q])]
                o = dict(words=' '.join(ref[i:j]), secs=len(clip) / 25, alone=' '.join(x for x in (left, alone[0]['text'], right) if x))
                t = time.time()
                for w in (1.0, 0.5, 2.0):
                    h = retake.decode_phrase(rec, E0, ep, left, right, tok, ex, weight=w); o['joint' if w == 1 else f'joint{w:g}'] = h[0]['text'] if h else nb[0]['text']
                    if w == 1: o['sec'] = round(time.time() - t, 2); o['nbest'] = [(x['text'], round(x['score'], 2)) for x in h]
                o['auto'], o['span'] = auto(rec, E0, ep, hyp, tok, alone); o['true_span'] = (p, q); r[name] = o
            f.write(json.dumps(r) + '\n'); f.flush()


def report(a):
    from r6_retake_stats import load
    D = load(a.dataset); R = [json.loads(l) for f in glob.glob(f'{OUT}/dec/phrase_{a.dataset}.*.jsonl') for l in open(f)]
    R = [r for r in R if (not a.half or half(r['person']) == a.half) and 'joint' in D[r['id']]['arms']]
    n = sum(len(r['ref'].split()) for r in R)
    print(f'{a.dataset} {a.half}: {len(R)} wrong first guesses, {n} words')
    rows = []
    for r in R:
        x = dict(n=len(r['ref'].split()), person=r['person'], first=dist(r['ref'], r['first']), whole=dist(r['ref'], D[r['id']]['arms']['joint']['nbest'][0]['text']))
        for s in ('err', 'ctx'):
            for k in ('alone', 'joint', 'joint0.5', 'joint2', 'auto'): x[f'{s} {k}'] = dist(r['ref'], r[s][k])
        rows.append(x)
    print(f'{"":<14}{"WER":>6}{"right":>7}   change against the first guess   seconds of video')
    for k in rows[0]:
        if k in ('n', 'person'): continue
        m, lo, hi = boot(rows, 'first', k); s = 0 if k == 'first' else np.mean([r['sent_s'] if k == 'whole' else r[k[:3]]['secs'] for r in R])
        print(f'{k:<14}{100 * sum(x[k] for x in rows) / n:>6.1f}{100 * np.mean([x[k] == 0 for x in rows]):>6.0f}%   {m:+6.1f} ({lo:+.1f} to {hi:+.1f})   {s:.1f}')
    for s in ('err', 'ctx'):
        ok = np.mean([(r[s]['span'] or [-1, -1])[0] < r[s]['true_span'][1] and (r[s]['span'] or [-1, -1])[1] > r[s]['true_span'][0] for r in R]); print(f'{s}: place found (overlaps) {100 * ok:.0f}%')


if __name__ == '__main__':
    main()
