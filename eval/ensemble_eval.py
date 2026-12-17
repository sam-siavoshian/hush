"""Two-model ensemble on hard sentences (LRS3 test). Split B = clips 300-499 (same as decode_sweep2 / vocab_bias),
split A = clips 0-199. weight2 = share of the second model (auto_avsr 20.3%) in decoder+CTC scores."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, jiwer
from eval.bench import load_clips
from hush.recognizer import Recognizer
from hush.ensemble import load_second_model, build_beam_search, SECOND_MODEL

ap = argparse.ArgumentParser(); ap.add_argument('--offset', type=int, default=300); ap.add_argument('--n', type=int, default=200)
ap.add_argument('--configs', default='m2,ens0.5'); ap.add_argument('--lm', type=float, default=0.3)
ap.add_argument('--ctc', type=float, default=0.1); ap.add_argument('--beam', type=int, default=20)
a = ap.parse_args(); torch.set_num_threads(4)
clips = load_clips(a.n, a.offset); refs = [r.strip() for _, r in clips]
rec = Recognizer(beam=a.beam, lm_weight=a.lm, ctc_weight=a.ctc)
m2 = load_second_model(SECOND_MODEL, len(rec.token_list), rec.train_args)
cache = f'/home/user/data/enc2_cache_{a.offset}_{a.n}.pt'
if os.path.exists(cache):
    encs = torch.load(cache)
else:
    with torch.no_grad():
        encs = {'e1': [rec.encode(v) for v, _ in clips],
                'e2': [m2.encoder(rec.normalize(v).unsqueeze(0), None)[0].squeeze(0) for v, _ in clips]}
    torch.save(encs, cache)
for name in a.configs.split(','):
    if name == 'm1':
        bs, set2 = rec.beam_search, (lambda e: None)
    else:
        w2 = 1.0 if name == 'm2' else float(name[3:])
        bs, set2 = build_beam_search(rec, m2, weight2=w2)
    t0 = time.time(); hyps = []
    with torch.no_grad():
        for e1, e2 in zip(encs['e1'], encs['e2']):
            set2(e2); hy = bs(e1)
            hyps.append(rec.tokens_to_text(hy[0].yseq.tolist()) if hy else '')
    out = dict(tag=f'ensemble_{name}', lm=a.lm, ctc=a.ctc, beam=a.beam, offset=a.offset, n=a.n, wer=round(jiwer.wer(refs, [h or '<e>' for h in hyps]), 4),
               sec_per_clip=round((time.time() - t0) / a.n, 2))
    print(json.dumps(out), flush=True)
    with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(out) + '\n')
