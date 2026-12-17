"""Speed vs accuracy of decoding options on 200 hard LRS3 sentences (clips 300-499), two models voting.
'exact' = the source-attention cache (hush/fast.py, same results); 'q8' = 8-bit dynamic quantization of the
decoders' and language model's linear layers; bN = beam size. Encoder time is measured separately on 20 clips."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, jiwer
from eval.bench import load_clips
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL

ap = argparse.ArgumentParser(); ap.add_argument('--configs', default='exact_b20,exact_b10,q8_b20,q8_b10')
ap.add_argument('--n', type=int, default=200); ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
torch.set_num_threads(a.threads)
clips = load_clips(a.n, 300); refs = [r.strip() for _, r in clips]
c = torch.load('/home/user/data/enc2_cache_300_200.pt'); encs = list(zip(c['e1'], c['e2']))[:a.n]
for name in a.configs.split(','):
    kind, beam = name.split('_b'); beam = int(beam)
    rec = Recognizer(beam=beam, second_model=SECOND_MODEL, fast=True, quantize=(kind == 'q8'))
    with torch.no_grad():
        rec.decode(encs[0], 1)
        t0 = time.time(); hyps = [(rec.decode(e, 1) or [{'text': ''}])[0]['text'] for e in encs]; dt = (time.time() - t0) / len(encs)
        t1 = time.time(); [rec.encode(v) for v, _ in clips[:20]]; enc_t = (time.time() - t1) / 20
    out = dict(tag=f'speed_{name}', n=len(encs), wer=round(jiwer.wer(refs, [h or '<e>' for h in hyps]), 4),
               decode_s=round(dt, 2), encode_s=round(enc_t, 2), threads=a.threads)
    print(json.dumps(out), flush=True)
    with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(out) + '\n')
