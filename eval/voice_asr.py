"""Transcribe every MEAD clip of an actor from its sound with Whisper, as the app feature would label voiced clips.
CPU only, audio decoded in memory, text + Whisper's own confidence cached in /home/user/data/voice/asr/{actor}.json.
Run under the heavy lock:  flock /home/user/data/locks/heavy.lock python eval/voice_asr.py --actors M007,...
"""
import argparse, time
import torch
from voice_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--actors', default=','.join(ACTORS)); ap.add_argument('--threads', type=int, default=3)
ap.add_argument('--batch', type=int, default=8); ap.add_argument('--max', type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads)
os.environ.setdefault('HF_HOME', f'{V}/hf'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import WhisperProcessor, WhisperForConditionalGeneration
proc = WhisperProcessor.from_pretrained(WHISPER); model = WhisperForConditionalGeneration.from_pretrained(WHISPER).eval()


@torch.no_grad()
def transcribe(waves):
    """-> [(text, confidence)]; confidence = average log-probability of the tokens Whisper wrote (greedy)."""
    feats = proc(waves, sampling_rate=16000, return_tensors='pt').input_features
    out = model.generate(feats, max_new_tokens=100, num_beams=1, do_sample=False, return_dict_in_generate=True, output_scores=True)
    tr = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    n0 = out.sequences.shape[1] - tr.shape[1]
    res = []
    for seq, sc in zip(out.sequences, tr):
        keep = [float(s) for t, s in zip(seq[n0:].tolist(), sc) if t != model.generation_config.pad_token_id and torch.isfinite(s)]
        res.append((proc.decode(seq, skip_special_tokens=True).strip(), float(np.mean(keep)) if keep else -9.0))
    return res


for actor in a.actors.split(','):
    out = f'{V}/asr/{actor}.json'; res = asr(actor)
    files = [f for f in sorted(glob.glob(f'{MEAD}/{actor}/*.mp4')) if os.path.basename(f)[:-4] not in res]
    if a.max: files = files[:a.max]
    t0 = time.time(); secs = 0.0
    for i in range(0, len(files), a.batch):
        fs = files[i:i + a.batch]; waves = [audio_16k(f) for f in fs]
        for f, w, (text, conf) in zip(fs, waves, transcribe(waves)):
            res[os.path.basename(f)[:-4]] = dict(text=text, conf=round(conf, 4), secs=round(len(w) / 16000, 2)); secs += len(w) / 16000
        json.dump(res, open(out + '.tmp', 'w'), indent=0); os.replace(out + '.tmp', out)
    if files:
        print(f'{actor}: {len(files)} clips, {secs:.0f}s of sound in {time.time() - t0:.0f}s ({a.threads} threads)', flush=True)
