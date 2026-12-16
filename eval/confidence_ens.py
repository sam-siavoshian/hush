"""Is the "Not sure" threshold still right with two models voting? Decodes LRS3 clips 300-499 with both models and
compares two confidence measures: the main decoder's average log-probability per word piece (as with one model) and
the average of both decoders'."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from eval.bench import load_clips
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
from hush.quality import LOW_CONF

torch.set_num_threads(4)
refs = [r.strip() for _, r in load_clips(200, 300)]
c = torch.load('/home/user/data/enc2_cache_300_200.pt')
rec = Recognizer(beam=20, second_model=SECOND_MODEL)
with torch.no_grad():
    hyps = [rec.decode((e1, e2), 1)[0] for e1, e2 in zip(c['e1'], c['e2'])]
texts = [h['text'] or '<e>' for h in hyps]
measures = {'main': [h['scores']['decoder'] / (h['ntok'] + 1) for h in hyps],
            'mean': [0.5 * (h['scores']['decoder'] + h['scores']['decoder2']) / (h['ntok'] + 1) for h in hyps]}
for name, conf in measures.items():
    conf = np.array(conf); low = conf < LOW_CONF
    sub = lambda m: round(jiwer.wer([r for r, k in zip(refs, m) if k], [t for t, k in zip(texts, m) if k]), 3) if m.any() else None
    out = dict(tag=f'confidence_ens_{name}', held_back=round(float(low.mean()), 3), wer_held_back=sub(low), wer_rest=sub(~low),
               threshold_for_10pct=round(float(np.quantile(conf, 0.1)), 3))
    print(json.dumps(out), flush=True)
    with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(out) + '\n')
