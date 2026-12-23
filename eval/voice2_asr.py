"""Whisper once more over each actor's 150 voiced clips, keeping what eval/voice_asr.py dropped: the log-probability
of every token, grouped into words. -> /home/user/data/voice2/asr/{actor}_{model}.json:
{clip: {"text", "conf", "secs", "words": [[word as written, [token log-probabilities]], ...]}}, and the seconds of
CPU time per clip. One clip at a time, greedy, exactly as hush/voice.py's Transcriber. Run under the heavy lock.

  python eval/voice2_asr.py [--model openai/whisper-base.en] [--actors M007,...] [--n 150]
"""
import argparse
import torch
from voice2_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--actors', default=','.join(ACTORS)); ap.add_argument('--threads', type=int, default=3)
ap.add_argument('--model', default=WHISPER); ap.add_argument('--n', type=int, default=150)
a = ap.parse_args(); torch.set_num_threads(a.threads)
os.environ.setdefault('HF_HOME', f'{V}/hf'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import WhisperProcessor, WhisperForConditionalGeneration
proc = WhisperProcessor.from_pretrained(a.model); model = WhisperForConditionalGeneration.from_pretrained(a.model).eval()
short = a.model.split('whisper-')[-1]


@torch.no_grad()
def transcribe(wave):
    feats = proc(wave, sampling_rate=16000, return_tensors='pt').input_features
    out = model.generate(feats, max_new_tokens=100, num_beams=1, do_sample=False, return_dict_in_generate=True, output_scores=True)
    sc = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
    seq = out.sequences[0]; n0 = len(seq) - len(sc); special = set(proc.tokenizer.all_special_ids)
    toks = [(t, float(s)) for t, s in zip(seq[n0:].tolist(), sc) if t not in special and t != model.generation_config.pad_token_id and torch.isfinite(s)]
    keep = [float(s) for t, s in zip(seq[n0:].tolist(), sc) if t != model.generation_config.pad_token_id and torch.isfinite(s)]
    words = []
    for t, s in toks:
        piece = proc.tokenizer.decode([t])
        if piece.startswith(' ') or not words:
            words.append([piece.strip(), [round(s, 4)]])
        else:
            words[-1][0] += piece; words[-1][1].append(round(s, 4))
    return proc.decode(seq, skip_special_tokens=True).strip(), float(np.mean(keep)) if keep else -9.0, words


for actor in a.actors.split(','):
    out = f'{V2}/asr/{actor}_{short}.json'; res = json.load(open(out)) if os.path.exists(out) else {}
    todo = [k for k in split(actor)['voiced'][:a.n] if k not in res]
    cpu = 0.0; secs = 0.0
    for i, k in enumerate(todo):
        w = audio_16k(f'{MEAD}/{actor}/{k}.mp4'); t0 = time.time()
        text, conf, words = transcribe(w); cpu += time.time() - t0; secs += len(w) / 16000
        res[k] = dict(text=text, conf=round(conf, 4), secs=round(len(w) / 16000, 2), words=words)
        if i % 25 == 24 or i + 1 == len(todo):
            json.dump(res, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
    if todo:
        log2(step='asr_time', model=a.model, actor=actor, clips=len(todo), sound_s=round(secs), s_per_clip=round(cpu / len(todo), 2), threads=a.threads,
             peak_gb=round(__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss / 1e6, 2))
