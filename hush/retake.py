"""Is a new sentence the last one, mouthed again? (docs/research/r6_retake.md)

People repeat a sentence when it was read wrong. Comparing the two texts does not find that: both may be misread, each in its
own way. Comparing what the lips say does. Used by --repeats in hush/app.py, which then keeps the more confident reading.
"""
from hush.rescore import SentenceScorer

SAME = -1.81   # alike() above this is a repeat. Measured on 2,698 pairs of different sentences: 1 false alarm; it finds 71%
#                (Lombard Grid, 78% of words misread) to 97% (CREMA-D) of repeats. Then tested on MEAD: 73%, 1 false in 900


def alike(rec, a, b, enough=float('-inf')):
    """a, b: two takes, each (encoder output, n-best list). How much worse each take's lips explain the other take's
    readings than their own best one, per word piece; the worse of the two directions. 0 = no worse. Stops after the first
    direction when that is below enough already, as for most new sentences."""
    worst, scorer = 0.0, SentenceScorer(rec)
    for (enc, own), (_, other) in ((b, a), (a, b)):
        own, other = [h['toks'] for h in own if h.get('toks')][:1], [h['toks'] for h in other if h.get('toks')][:10]
        if not own or not other:
            return float('-inf')
        scorer.set_input(enc)
        lips = [scorer.total(s, dict(scorer.weights, lm=0.0)) for s in scorer.score(own + other)]
        worst = min(worst, (max(lips[1:]) - lips[0]) / len(own[0]))
        if worst <= enough:
            break
    return worst
