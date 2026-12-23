"""Who trains on what. Per actor, written to /home/user/data/voice/splits/{actor}.json and labels/{actor}_*.json:

  test    the 50 test clips of the frozen split (eval/selfadapt_lib.py). Never trained on.
  rec20   the 20 "recorded" clips of the earlier study (first 20 of the frozen pool), with true text.
  voiced  other clips of the actor whose sentence is not one of the test sentences, in a fixed random order (clips
          that also have an earlier Whisper small.en transcript come first, so that recognizer can be compared on
          the same clips); the first 50 / 150 / 300 are the voiced sets, each smaller set part of the larger.
          Labels: this study's Whisper base.en text (w50, w150, w300), the true text (t50, t150, t300), the earlier
          small.en text where every clip has one (s50, s150).
  A clip with no true text (eval/voice_truth.py could not tell which sentence it is) is not used.
  crop_first.json lists the voiced clips that still need mouth crops (eval/voice_crop.py).

  python eval/voice_split.py [--actors M009,W036]     # safe to re-run: the order is fixed, failed crops are skipped
"""
import argparse, random
from voice_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--actors', default=','.join(ACTORS)); ap.add_argument('--n', type=int, default=300)
ap.add_argument('--spare', type=int, default=10)
a = ap.parse_args()
T = truth()
old = {}
for f in sorted(glob.glob(f'{MEAD}/*.json') + glob.glob('/home/user/data/mead_extra/*.json')):
    old.update({k[:-4]: norm(v) for k, v in json.load(open(f)).items()})
first = json.load(open(f'{V}/crop_first.json')) if os.path.exists(f'{V}/crop_first.json') else {}
for actor in a.actors.split(','):
    fz = json.load(open(f'{FROZEN}/{actor}.json')); A = asr(actor)
    test = fz['test']; rec20 = fz['pool'][:20]
    assert all(k in T for k in test + rec20), [k for k in test + rec20 if k not in T]
    test_sent = {T[k] for k in test}
    cand = [k for k in sorted(A) if k not in test and k not in rec20 and k in T and T[k] not in test_sent]
    leak = sum(k not in test and T.get(k) in test_sent for k in A)
    random.Random(0).shuffle(cand)
    cand = [k for k in cand if k in old] + [k for k in cand if k not in old]
    has = lambda k: os.path.exists(f'{CROPS}/{actor}/{k}.npy')
    order = [k for k in cand if not os.path.exists(f'{CROPS}/{actor}/{k}.npy.none')]
    voiced = order[:a.n]
    first[actor] = [k for k in order[:a.n + a.spare] if not has(k)]
    s = dict(test=test, rec20=rec20, voiced=voiced, n_candidates=len(cand), n_test_sentence_clips=leak, n_clips=len(A),
             n_no_truth=sum(k not in T for k in A), n_small_en=sum(k in old for k in voiced))
    json.dump(s, open(f'{V}/splits/{actor}.json', 'w'))
    json.dump({k: T[k] for k in rec20}, open(f'{V}/labels/{actor}_rec20.json', 'w'))
    for n in (50, 150, 300):
        json.dump({k: norm(A[k]['text']) for k in voiced[:n]}, open(f'{V}/labels/{actor}_w{n}.json', 'w'))
        json.dump({k: T[k] for k in voiced[:n]}, open(f'{V}/labels/{actor}_t{n}.json', 'w'))
        if all(k in old for k in voiced[:n]):
            json.dump({k: old[k] for k in voiced[:n]}, open(f'{V}/labels/{actor}_s{n}.json', 'w'))
    print(f'{actor}: {len(A)} clips, {leak} more say a test sentence, {s["n_no_truth"]} without true text, {len(cand)} candidates '
          f'({sum(k in old for k in cand)} with a small.en transcript); voiced {len(voiced)}, {sum(has(k) for k in voiced)} cropped; '
          f'different sentences in the first 50/150/300: ' + '/'.join(str(len({T[k] for k in voiced[:n]})) for n in (50, 150, 300))
          + f'; of the 50 test sentences {len(test_sent)} differ, {len(test_sent & {T[k] for k in rec20})} are among the 20 recorded')
json.dump(first, open(f'{V}/crop_first.json.tmp', 'w')); os.replace(f'{V}/crop_first.json.tmp', f'{V}/crop_first.json')
