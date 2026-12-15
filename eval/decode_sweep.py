"""Sweep decoding options (beam, LM/CTC weights, flip-TTA) on LRS3 test clips: accuracy and speed."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, jiwer
from eval.bench import load_clips
from hush.recognizer import Recognizer
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=60); ap.add_argument('--offset', type=int, default=0)
ap.add_argument('--configs', default='base'); a = ap.parse_args(); torch.set_num_threads(4)
clips = load_clips(a.n, a.offset); refs = [r for _, r in clips]
CONF = {'base': dict(beam=40), 'beam20': dict(beam=20), 'beam10': dict(beam=10), 'tta': dict(beam=40, tta=True), 'tta_b20': dict(beam=20, tta=True),
        'lm0.4': dict(beam=40, lm_weight=0.4), 'lm0.2': dict(beam=40, lm_weight=0.2), 'ctc0.2': dict(beam=40, ctc_weight=0.2), 'pen0.5': dict(beam=40, penalty=0.5)}
for name in a.configs.split(','):
    c = dict(CONF[name]); tta = c.pop('tta', False)
    rec = Recognizer(**c); t0 = time.time(); hyps = []
    for v, _ in clips:
        nb = rec(v, nbest=1, tta=tta); hyps.append(nb[0]['text'] if nb else '')
    w = jiwer.wer(refs, [h or '<e>' for h in hyps]); sec = (time.time() - t0) / len(clips)
    out = dict(tag=f'sweep_{name}', n=a.n, offset=a.offset, wer=round(w, 4), sec_per_clip=round(sec, 2)); print(json.dumps(out), flush=True)
    with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(out) + '\n')
