"""How much of the test's error comes from crops that do not show the mouth.

The 96x96 crops of p0.parquet were made by whoever prepared the file. In some clips the crop jumps and shows a cheek.
1. shake = mean frame-to-frame shift of the whole crop (phase correlation, pixels). It uses no text and no model.
2. 220 clips (the 132 shakiest and 88 random others, shuffled) were sorted by eye from 12 frames each, without text or
   results in view: M mouth out of the crop in some frames, S side view, L blurred, blocky or very dark, F fine.
   One rater, one pass; 14 bad clips had been looked at before with their text.

    python eval/r6_diagnose_crops.py          # caches the shake in r6/diagnose/shake.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from eval.r6_diagnose_lib import *

EYE = dict(
    M='193 187 358 24 294 603 133 646 70 415 329 559 357 538 510 32 26 285 349 34 423 48 447 346 435 360 350 359 405 283 351 185 467 263 308 509 355 231 191 536 356 12 380 331 596 647 151 451 649 440 36 69 511 600 581',
    S='516 354 521 240 186 128 107 112 159 361 265 147 152 651 433 252 552 324 226 5 648 225 414 445 208 612 610 284 443 640 74 431',
    L='175 337 267 158 169 166 172 104 177 336 23 171 165 170 531 163 167 344 162 218 398',
    F='352 80 332 103 198 421 269 223 456 56 599 0 384 626 392 101 243 345 219 38 499 524 131 291 304 455 91 314 589 30 450 200 583 326 570 320 601 45 420 130 537 201 609 553 76 87 37 434 129 457 256 419 567 428 411 309 606 233 85 13 89 638 305 378 '
      '547 556 625 98 515 4 46 301 44 388 594 478 506 401 522 277 204 461 484 368 22 213 373 489 348 491 387 47 150 473 540 469 290 576 52 374 390 377 412 446 135 418 487 653 194 288 3 53')
EYE = {int(i): k for k, s in EYE.items() for i in s.split()}


def shake():
    p = f'{D}/shake.json'
    if os.path.exists(p): return {int(k): v for k, v in json.load(open(p)).items()}
    out = {}; h = cv2.createHanningWindow((96, 96), cv2.CV_32F)
    for i in sorted(nbest()):
        f = np.load(f'/home/user/data/roi/lrs3/{i}.npy').astype(np.float32)
        s = np.array([cv2.phaseCorrelate(a, b, h)[0] for a, b in zip(f[:-1], f[1:])]) if len(f) > 1 else np.zeros((1, 2)); out[i] = float(np.abs(s).mean())
    json.dump(out, open(p, 'w')); return out


if __name__ == '__main__':
    J = shake(); T = rows(f'{D}/truth.jsonl'); ids = sorted(T); talk = {i: meta()[i]['talk'] for i in ids}
    e = {i: edits(T[i]['hyp'].split(), T[i]['ref'].split()) for i in ids}; n = {i: len(T[i]['ref'].split()) for i in ids}; N, E = sum(n.values()), sum(e.values())
    def line(name, q, g=True):
        lo, hi = boot([e[i] for i in q], [n[i] for i in q], [talk[i] for i in q]); print(f"  {name:36s} {len(q):4d} clips {sum(n[i] for i in q):5d} words  WER {100 * sum(e[i] for i in q) / sum(n[i] for i in q):5.1f}% ({lo:.0f}-{hi:.0f} over talks)  {100 * sum(e[i] for i in q) / E:4.1f}% of all errors")
    o = sorted(ids, key=lambda i: J[i]); print('BY SHAKE OF THE CROP (fifths, pixels per frame)')
    for k in range(5): q = o[k * len(o) // 5:(k + 1) * len(o) // 5]; line(f'{J[q[0]]:.2f} to {J[q[-1]]:.2f}', q)
    line('the steadier four fifths', o[:4 * len(o) // 5])
    top = set(o[-132:]); print('BY EYE (220 clips; shakiest fifth and a sample of the rest apart)')
    for k, name in (('M', 'mouth out of the crop at times'), ('S', 'side view'), ('L', 'blurred, blocky, dark'), ('F', 'fine')):
        for lab, cond in (('shaky', True), ('others', False)):
            q = [i for i in ids if EYE.get(i) == k and (i in top) == cond]
            if len(q) > 1: line(f'{name}, {lab}', q)
    # whole set, weighting the sampled 88 up to the 529 they stand for
    w = {i: 1.0 if i in top else 529 / 88 for i in EYE}; te = sum(w[i] * e[i] for i in EYE); tn = sum(w[i] * n[i] for i in EYE)
    print(f'  estimate for all 661 clips (weighted; its total WER {100 * te / tn:.1f}% against the true {100 * E / N:.1f}%):')
    for k in 'MSLF': a = sum(w[i] * e[i] for i in EYE if EYE[i] == k); b = sum(w[i] * n[i] for i in EYE if EYE[i] == k); print(f'    {k}: {100 * b / tn:4.1f}% of words, WER {100 * a / b:4.1f}%, {100 * a / te:4.1f}% of errors')
    print('  same talks only (speaker held fixed): shaky half against steady half of each talk with 4+ clips')
    d = []
    for t in set(talk.values()):
        q = sorted((i for i in ids if talk[i] == t), key=lambda i: J[i])
        if len(q) >= 4: h = len(q) // 2; f = lambda s: 100 * sum(e[i] for i in s) / sum(n[i] for i in s); d.append(f(q[-h:]) - f(q[:h]))
    d = np.array(d); b = np.random.default_rng(0).choice(d, (5000, len(d))).mean(1); print(f'    {len(d)} talks: {d.mean():+.1f} points ({np.percentile(b, 2.5):+.1f} to {np.percentile(b, 97.5):+.1f})')
