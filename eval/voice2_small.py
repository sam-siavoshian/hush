"""Whisper small.en labels for each actor's 150 voiced clips, with the tool and settings of the earlier transcripts
(faster-whisper, int8, beam 5; eval/mead_fetch.py), which is already in this machine's cache: nothing is downloaded.
Clips that have an earlier small.en transcript keep it; the rest are transcribed now. Writes
/home/user/data/voice2/labels/{actor}_s150.json and logs the label error and the seconds per clip.
The app's environment has no faster-whisper; run under the heavy lock with
  HF_HUB_OFFLINE=1 uv run --offline --no-project --with faster-whisper python eval/voice2_small.py --actors M009,W036,W038
"""
import argparse, resource
from voice2_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--actors', default=','.join(TEST)); ap.add_argument('--threads', type=int, default=3)
ap.add_argument('--model', default='small.en'); ap.add_argument('--redo', type=int, default=0, help='also time this many clips that already have a transcript')
a = ap.parse_args()
from faster_whisper import WhisperModel
m = WhisperModel(a.model, device='cpu', compute_type='int8', cpu_threads=a.threads)
T = truth()
old = {}
for f in sorted(glob.glob(f'{MEAD}/*.json') + glob.glob('/home/user/data/mead_extra/*.json')):
    old.update({k[:-4]: v for k, v in json.load(open(f)).items()})
for actor in a.actors.split(','):
    ks = split(actor)['voiced'][:150]; out = f'{V2}/asr/{actor}_fw_{a.model}.json'
    res = json.load(open(out)) if os.path.exists(out) else {}
    todo = [k for k in ks if k not in old and k not in res] + [k for k in ks if k in old][:a.redo]
    cpu, same = 0.0, []
    for k in todo:
        w = audio_16k(f'{MEAD}/{actor}/{k}.mp4'); t0 = time.time()
        segs, _ = m.transcribe(w, language='en', beam_size=5, condition_on_previous_text=False)
        text = ' '.join(s.text.strip() for s in segs).strip(); cpu += time.time() - t0
        if k in old:
            same.append(norm(text) == norm(old[k]))
        else:
            res[k] = text
    json.dump(res, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
    lab = {k: norm(old[k] if k in old else res[k]) for k in ks}
    json.dump(lab, open(f'{V2}/labels/{actor}_s150.json', 'w'))
    base = json.load(open(f'{V}/labels/{actor}_w150.json'))
    log2(step='small_labels', actor=actor, model='faster-whisper ' + a.model, clips=len(ks), transcribed_now=len(todo), earlier=sum(k in old for k in ks),
         retimed_same_text=f'{sum(same)}/{len(same)}', s_per_clip=round(cpu / max(1, len(todo)), 2), threads=a.threads,
         wer_small=round(wer([T[k] for k in ks], [lab[k] for k in ks]), 4), wer_base=round(wer([T[k] for k in ks], [base[k] for k in ks]), 4),
         peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
