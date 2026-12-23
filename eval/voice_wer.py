"""How wrong Whisper's labels are, per speaker, against the true text (eval/voice_truth.py), and what filtering by
Whisper's own confidence would keep. Contractions are spelled out on both sides (an actor may read "you are" where
the script says "you're"); a homophone (TALE / TAIL) counts as an error although the lips cannot tell.

  python eval/voice_wer.py [--log]
"""
import argparse
from voice_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--log', action='store_true'); a = ap.parse_args()
CON = {"I'LL": 'I WILL', "YOU'RE": 'YOU ARE', "YOU'VE": 'YOU HAVE', "DON'T": 'DO NOT', "DOESN'T": 'DOES NOT', "DIDN'T": 'DID NOT',
       "IT'D": 'IT WOULD', "IT'S": 'IT IS', "HAVEN'T": 'HAVE NOT', "I'D": 'I WOULD', "WE'RE": 'WE ARE', "HE'S": 'HE IS',
       "THAT'S": 'THAT IS', "I'M": 'I AM', "WON'T": 'WILL NOT', "CAN'T": 'CAN NOT', "THERE'S": 'THERE IS', "LET'S": 'LET US'}
ex = lambda t: ' '.join(CON.get(w, w) for w in t.split())
T = truth()
old = {}
for f in sorted(glob.glob(f'{MEAD}/*.json') + glob.glob('/home/user/data/mead_extra/*.json')):
    old.update({k[:-4]: norm(v) for k, v in json.load(open(f)).items()})
print('speaker   clips  WER all  exact | voiced-300 WER, exact | conf>=-0.6: kept, WER | conf>=-0.4: kept, WER | same clips: base.en vs small.en (n)')
rows = []
for actor in ACTORS:
    A = asr(actor)
    if not A:
        continue
    ks = [k for k in A if k in T]
    e = {k: dist(ex(T[k]), ex(norm(A[k]['text']))) for k in ks}; n = {k: len(ex(T[k]).split()) for k in ks}
    w = lambda sel: sum(e[k] for k in sel) / max(1, sum(n[k] for k in sel))
    sp = split(actor) if os.path.exists(f'{V}/splits/{actor}.json') else {}
    v = [k for k in sp.get('voiced', []) if k in e]
    f6 = [k for k in v if A[k]['conf'] >= -0.6]; f4 = [k for k in v if A[k]['conf'] >= -0.4]
    both = [k for k in ks if k in old]
    r = dict(actor=actor, clips=len(ks), no_truth=len(A) - len(ks), wer=w(ks), exact=float(np.mean([e[k] == 0 for k in ks])),
             voiced_wer=w(v), voiced_exact=float(np.mean([e[k] == 0 for k in v])) if v else 0,
             keep06=len(f6) / max(1, len(v)), wer06=w(f6), keep04=len(f4) / max(1, len(v)), wer04=w(f4), n_both=len(both), base_en=w(both),
             small_en=sum(dist(ex(T[k]), ex(old[k])) for k in both) / max(1, sum(n[k] for k in both)),
             wer_150=w(v[:150]), wer_50=w(v[:50]), rec20_test=None)
    rows.append(r)
    print(f"{actor}{' (tune)' if actor in TUNE else '       '} {r['clips']:4d}  {r['wer']:6.1%}  {r['exact']:5.0%} | {r['voiced_wer']:6.1%} {r['voiced_exact']:5.0%} | "
          f"{r['keep06']:4.0%} {r['wer06']:6.1%} | {r['keep04']:4.0%} {r['wer04']:6.1%} | {r['base_en']:6.1%} vs {r['small_en']:6.1%} ({r['n_both']})")
    if a.log:
        log_result(step='whisper_wer', model=WHISPER, **{k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items() if x is not None})
if rows:
    print('mean      ', ' '.join(f'{k} {np.mean([r[k] for r in rows]):.1%}' for k in ('wer', 'voiced_wer', 'wer06', 'wer04', 'base_en', 'small_en')))
