"""Arm (f): the 150 voiced clips, keeping only those Whisper is fairly sure of (confidence at least -0.6) that also pass
the app's other checks (hush/voice.py: at least 3 words, no digits, a plausible number of words per second).
Writes labels/{actor}_f150.json. The app itself uses a looser -1.0 because this arm lost (docs/research/voice_labels.md).
"""
from voice_lib import *
from hush import voice

CONF = -0.6

T = truth()
for actor in ACTORS:
    A = asr(actor); v = split(actor)['voiced'][:150]; keep = {}; why = {}
    for k in v:
        label, reason = voice.clean(A[k]['text'])
        if label is None: why[reason] = why.get(reason, 0) + 1; continue
        if A[k]['conf'] < CONF: why['not sure'] = why.get('not sure', 0) + 1; continue
        if not voice.plausible(len(label.split()), A[k]['secs']): why['length'] = why.get('length', 0) + 1; continue
        keep[k] = norm(A[k]['text'])
    json.dump(keep, open(f'{V}/labels/{actor}_f150.json', 'w'))
    w = lambda ks: wer([T[k] for k in ks], [norm(A[k]['text']) for k in ks])
    log_result(step='filter', actor=actor, kept=len(keep), of=len(v), dropped=why, wer_all=round(w(v), 4), wer_kept=round(w(list(keep)), 4))
