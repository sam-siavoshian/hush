"""Hard open-vocabulary sentences (LRS3 test): flip-TTA and decoder weights, on cached encoder outputs.
Saves the 10-best of every config for later rescoring experiments."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from eval.bench import load_clips
from hush.recognizer import Recognizer, B
from pipelines.model import get_beam_search_decoder

ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=200); ap.add_argument('--offset', type=int, default=300)
ap.add_argument('--configs', default='base,flip,lm0.5,lm0.15,ctc0.3,pen1'); a = ap.parse_args(); torch.set_num_threads(4)
CONF = {'base': dict(), 'flip': dict(tta=True), 'lm0.5': dict(lm_weight=0.5), 'lm0.15': dict(lm_weight=0.15),
        'ctc0.3': dict(ctc_weight=0.3), 'pen1': dict(penalty=1.0), 'lm0.4': dict(lm_weight=0.4), 'ctc0.2': dict(ctc_weight=0.2),
        'pen0.5': dict(penalty=0.5), 'lm0.4ctc0.2': dict(lm_weight=0.4, ctc_weight=0.2), 'beam40': dict(beam=40)}
clips = load_clips(a.n, a.offset); refs = [r for _, r in clips]
rec = Recognizer(beam=20)
cache = f'/home/user/data/enc_cache_{a.offset}_{a.n}.pt'
if os.path.exists(cache):
    encs = torch.load(cache)
else:
    encs = {'plain': [rec.encode(v) for v, _ in clips], 'flip': [rec.encode(v, tta=True) for v, _ in clips]}
    torch.save(encs, cache)
LM = (f'{B}/language_models/lm_en_subword/model.pth', f'{B}/language_models/lm_en_subword/model.json')
os.makedirs('/home/user/data/nbest2', exist_ok=True)
for name in a.configs.split(','):
    c = dict(beam=20, ctc_weight=0.1, lm_weight=0.3, penalty=0.0); c.update(CONF[name]); tta = c.pop('tta', False)
    rec.beam_search = get_beam_search_decoder(rec.model, rec.token_list, *LM, c['penalty'], c['ctc_weight'], c['lm_weight'], c['beam'])
    rec.beam_search.eval(); t0 = time.time(); nbs = []
    for e in encs['flip' if tta else 'plain']:
        nbs.append(rec.decode(e, nbest=10))
    hyps = [nb[0]['text'] if nb else '' for nb in nbs]
    w = jiwer.wer(refs, [h or '<e>' for h in hyps])
    out = dict(tag=f'dec2_{name}', n=a.n, offset=a.offset, wer=round(w, 4), sec_per_clip=round((time.time() - t0) / a.n, 2))
    print(json.dumps(out), flush=True)
    with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(out) + '\n')
    with open(f'/home/user/data/nbest2/{name}_{a.offset}_{a.n}.jsonl', 'w') as f:
        for r, nb in zip(refs, nbs): f.write(json.dumps(dict(ref=r, nbest=nb)) + '\n')
