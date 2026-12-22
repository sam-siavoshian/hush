"""Fresh test split C for the word-flag test (docs/research/word_correction.md): the LRS3 test clips that are in
neither split A (0-199) nor split B (300-499): clips 200-299 and 500-660, 261 clips. Makes the n-best list the way
eval/mbr_nbest.py made splits A and B: encoder outputs of both models (as eval/ensemble_eval.py cached them), then
the app's search (both models voting, beam 20, CTC 0.1, LM 0.3, 8-bit decoders, hush/fast.py), every ended
hypothesis kept. Only the fused list is made (the word experiments read nothing else): the single-model lists and
the teacher-forced rescoring of mbr_nbest.py are left out. Rows have the same fields for what they hold.

Runs in parts so that no run holds the machine-wide lock for long; finished work is skipped.

    flock /home/user/data/locks/heavy.lock python eval/wc_nbest_c.py --stage enc --part 0   # parts 0..2
    flock /home/user/data/locks/heavy.lock python eval/wc_nbest_c.py --stage dec --part 0
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch

DATA = '/home/user/data/mbr'
C = list(range(200, 300)) + list(range(500, 661))
PARTS = 3
ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=('enc', 'dec')); ap.add_argument('--part', type=int, default=0)
ap.add_argument('--threads', type=int, default=3); ap.add_argument('--beam', type=int, default=20)
a = ap.parse_args(); torch.set_num_threads(a.threads)
ids = C[a.part::PARTS]
cache = f'{DATA}/enc_C_{a.part}.pt'
labels = json.load(open('/home/user/data/roi/lrs3/labels.json'))

if a.stage == 'enc':
    if os.path.exists(cache): sys.exit(0)
    from hush.recognizer import Recognizer
    from hush.ensemble import load_second_model, SECOND_MODEL
    rec = Recognizer(beam=a.beam, lm_weight=0.3, ctc_weight=0.1)
    m2 = load_second_model(SECOND_MODEL, len(rec.token_list), rec.train_args)
    e1, e2 = [], []; t = time.time()
    with torch.no_grad():
        for i in ids:
            v = np.load(f'/home/user/data/roi/lrs3/{i}.npy')
            e1.append(rec.encode(v)); e2.append(m2.encoder(rec.normalize(v).unsqueeze(0), None)[0].squeeze(0))
    torch.save(dict(ids=ids, e1=e1, e2=e2), cache + '.tmp'); os.replace(cache + '.tmp', cache)
    print(f'encoded {len(ids)} clips in {time.time() - t:.0f} s', flush=True)
else:
    from eval.mbr_lib import load_decoders, hyps_of
    from hush.recognizer import Recognizer
    if not hasattr(Recognizer, 'plm'):
        Recognizer.plm = None   # load_decoders builds the object without __init__; newer code reads this attribute (no personal LM here)
    out = f'{DATA}/nbest_C.jsonl'
    done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
    if all(i in done for i in ids): sys.exit(0)
    encs = torch.load(cache, mmap=True)
    rec, _ = load_decoders(a.beam)
    with open(out, 'a') as f, torch.no_grad():
        for k, i in enumerate(encs['ids']):
            if i in done: continue
            e1, e2 = encs['e1'][k].clone(), encs['e2'][k].clone()
            t = time.time(); rec._set_second(e2); hs = hyps_of(rec, rec.beam_search(e1)); sec = time.time() - t
            hyps = [dict(text=h['text'], toks=h['toks'], beam={'fused': h['score']}, rank={'fused': r},
                         **({'beam_parts': h['scores']} if r == 0 else {})) for r, h in enumerate(hs)]
            f.write(json.dumps(dict(i=i, ref=labels[i].upper().strip(), frames=int(e1.shape[0]), hyps=hyps, sec={'fused': round(sec, 3)})) + '\n'); f.flush()
            print(i, round(sec, 2), len(hs), '|', labels[i].upper().strip(), '|', hs[0]['text'] if hs else '', flush=True)
