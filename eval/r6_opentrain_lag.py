"""How far apart are picture and sound in each talk? The lip model places the known words in time by the picture alone (CTC
forced alignment, untrained weights); the speech recognizer placed them by the sound. Lag = lip time minus sound time.

    python eval/r6_opentrain_lag.py measure --per-talk 5    # -> $OT/lag.jsonl (resumable)
    python eval/r6_opentrain_lag.py report

Works for lags the clip can still show (up to about its own length); beyond that lips and text no longer match at all and
r6_opentrain_data.py's text match drops the clip.
"""
import os, sys, json, argparse, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT
import r6_opentrain_data as D


def place(logp, y, blank=0):
    """First frame of every label on the best CTC path (Viterbi). logp: (T, V)."""
    T, S = len(logp), 2 * len(y) + 1; lab = np.full(S, blank); lab[1::2] = y; e = logp[:, lab]; s = np.full(S, -np.inf); s[:2] = e[0, :2]; back = np.zeros((T, S), np.int8)
    skip = np.zeros(S, bool); skip[3::2] = lab[3::2] != lab[1:-2:2]
    for t in range(1, T):
        c = np.stack([s, np.r_[-np.inf, s[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, s[:-2]], -np.inf)]); back[t] = c.argmax(0); s = c.max(0) + e[t]
    k = S - 1 if s[-1] > s[-2] else S - 2; at = np.zeros(len(y), int); score = s.max()
    for t in range(T - 1, -1, -1):
        if k % 2: at[k // 2] = t
        k -= back[t, k]
    return at, score / T


def word_lags(logp, words, tok):
    """(lip time - sound time) for every word the recognizer timed. words: [(text, start in s)]."""
    from hush.adapt import normalize_text
    from hush.voice import SMALL_NUMBERS
    y, first, ts = [], [], []
    for w, t in words:
        b = w.strip('.,?!:;'); c = normalize_text(SMALL_NUMBERS[int(b)] if b.isdigit() and int(b) < 13 else w); p = tok(c) if c else []
        if p: first.append(len(y)); ts.append(t); y += p
    if len(ts) < 4 or 2 * len(y) + 1 > 2 * len(logp): return None
    at, _ = place(logp, np.array(y)); return at[first] / 25 - np.array(ts)


def measure(per_talk):
    import torch
    from hush.recognizer import Recognizer
    from hush.adapt import Tokenizer, to_input
    from r6_opentrain_fast import prepare, encode
    torch.set_num_threads(int(os.environ.get('THREADS', 4))); rec = Recognizer(device='cpu', beam=5, fast=False); tok = Tokenizer(rec.token_list); m = prepare(rec.model).eval()
    f = f'{OT}/lag.jsonl'; done = {json.loads(l)['id'] for l in open(f)} if os.path.exists(f) else set(); n = {}; t0 = time.time(); k = bad = 0
    with torch.no_grad(), open(f, 'a') as out:
        for c in sorted(D.clips(all_clips=True), key=lambda c: (c['talk'], c['k'] * 7 % 11)):
            n[c['talk']] = n.get(c['talk'], 0) + 1
            if n[c['talk']] > per_talk or c['id'] in done: continue
            with torch.autocast('cpu', dtype=torch.bfloat16): lo = m.ctc.ctc_lo(encode(m, to_input(D.crops(c)).unsqueeze(0)))
            d = word_lags(lo.float().log_softmax(-1)[0].numpy(), c['words'], tok)
            if d is None: bad += 1
            else: out.write(json.dumps(dict(id=c['id'], talk=c['talk'], lag=round(float(np.median(d)), 3), iqr=round(float(np.subtract(*np.percentile(d, [75, 25]))), 3), words=len(d))) + '\n'); out.flush(); k += 1
    print(k, 'clips measured,', bad, 'without enough timed words, in', round(time.time() - t0), 's')


def talk_lags():
    g = {}
    for l in open(f'{OT}/lag.jsonl'): r = json.loads(l); g.setdefault(r['talk'], []).append(r['lag'])
    return {t: (float(np.median(v)), float(np.median(np.abs(np.array(v) - np.median(v)))), len(v)) for t, v in g.items()}


def out_of_step(far=0.35, loose=0.2):
    """{talk: why} to leave out: picture and sound more than `far` apart (a clip has at most 0.3 s of pause around its words), or no
    steady lag. Zero means in step: 27 clips of three NASA recordings known to be in step read 0.00 s (one recording 0.08 s)."""
    if not os.path.exists(f'{OT}/lag.jsonl'): raise SystemExit('run r6_opentrain_lag.py measure first')
    return {t: f'lag {x[0]:+.2f} s' if abs(x[0]) > far else f'lag not steady ({x[1]:.2f} s)' for t, x in talk_lags().items() if abs(x[0]) > far or x[1] > loose}


def report():
    L = talk_lags(); v = np.array([x[0] for x in L.values()]); s = np.array([x[1] for x in L.values()]); mid = 0.0; src = D.talks()
    print(len(L), 'talks; talk lag percentiles 1/5/25/50/75/95/99', np.percentile(v, [1, 5, 25, 50, 75, 95, 99]).round(2), 's; spread inside a talk 50/90', np.percentile(s, [50, 90]).round(2))
    B = out_of_step(); print('left out:', len(B), 'talks', B)
    for a in (.1, .2, .3, .5, 1): print(f'  more than {a} s apart: {(np.abs(v - mid) > a).sum()} talks')
    for y in sorted({t['source'] for t in src.values()}):
        x = [L[t][0] for t in L if src[t]['source'] == y]
        if x: print(' ', y, len(x), 'talks, median', round(float(np.median(x)), 3))
    for t in sorted(L, key=lambda t: -abs(L[t][0] - mid))[:12]: print('   ', t, 'lag %.2f spread %.2f clips %d' % L[t])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--per-talk', type=int, default=5); a = ap.parse_args()
    measure(a.per_talk) if a.cmd == 'measure' else report()
