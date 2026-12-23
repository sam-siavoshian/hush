"""True text for MEAD clips. MEAD ships no per-clip text; every actor reads the same script (142 TIMIT sentences,
each many times across emotions and actors). The script was rebuilt by hand from the transcripts of the clearest
speakers (/home/user/data/voice/canon.txt, one sentence per line, corrected against TIMIT where Whisper mis-heard a
word in most takes: LEAP not LIVE, STEPLADDERS not STEP LETTERS). Each clip is then given the script sentence
closest (in letters) to any of its transcripts: this study's Whisper base.en one and the earlier small.en /
medium.en ones. A clip is left without true text when no sentence is clearly closest; such clips are never used.
So "true" here means the sentence the actor was reading; a slip of the actor's tongue is not caught.

  python eval/voice_truth.py          # -> /home/user/data/voice/truth.json, truth_report.txt (for the hand check)
"""
import collections
from rapidfuzz.distance import Levenshtein as L
from voice_lib import *

canon = [l.strip() for l in open(f'{V}/canon.txt') if l.strip()]
tr = collections.defaultdict(list)   # clip -> transcripts (this study's first)
for actor in ACTORS:
    for k, v in asr(actor).items():
        tr[k].append(norm(v['text']))
for f in sorted(glob.glob(f'{MEAD}/*.json') + glob.glob('/home/user/data/mead_extra/*.json')):
    for k, v in json.load(open(f)).items():
        if k[:-4] in tr:
            tr[k[:-4]].append(norm(v))
fixes = json.load(open(f'{V}/truth_fixes.json')) if os.path.exists(f'{V}/truth_fixes.json') else {}   # {clip: text or ""} set by hand
out, unsure = {}, []
for k in sorted(tr):
    if k in fixes:
        if fixes[k]: out[k] = fixes[k]
        continue
    d = sorted((min(L.normalized_distance(t, c) for t in tr[k] if t) if any(tr[k]) else 1.0, c) for c in canon)
    (d1, c1), (d2, c2) = d[0], d[1]
    if c2.startswith(c1) or c1.startswith(c2):   # the two-sentence clip and its first sentence: the next candidate decides the margin
        d2 = d[2][0]
    if d1 <= 0.45 and d2 - d1 >= 0.15:
        out[k] = c1
    else:
        unsure.append((k, round(d1, 2), c1, tr[k]))
json.dump(out, open(f'{V}/truth.json', 'w'))
json.dump([(k, c1) for k, _, c1, _ in unsure], open(f'{V}/truth_unsure.json', 'w'))
with open(f'{V}/truth_report.txt', 'w') as f:
    for k, d1, c1, ts in unsure:
        f.write(f'{k[:4]}{k[-4:]} {k.split("_")[1]} {d1} | {c1} | ' + ' / '.join(ts) + '\n')
per = collections.Counter(k[:4] for k in tr); got = collections.Counter(k[:4] for k in out)
print(len(canon), 'script sentences;', len(out), 'of', len(tr), 'clips have true text;', {a: f'{got[a]}/{per[a]}' for a in sorted(per)})
