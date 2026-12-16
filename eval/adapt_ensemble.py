"""Does personalization still help when two models vote? Per CREMA-D actor (same split as adapt_sweep.py:
adapt on 6 sentences, test on the other 6): main model alone vs the two-model ensemble, before and after
adapting the main model only, and after adapting both models."""
import sys, os, glob, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from hush.recognizer import Recognizer
from hush.ensemble import load_second_model, build_beam_search, SECOND_MODEL
from hush.adapt import adapt

SENT = None
TRAIN = {'IEO', 'TIE', 'IOM', 'IWW', 'TAI', 'MTI'}
ap = argparse.ArgumentParser(); ap.add_argument('--actors', default='1015,1085,1048'); ap.add_argument('--beam', type=int, default=10)
a = ap.parse_args(); torch.set_num_threads(4)
from eval.e2e_cremad import SENT
rec = Recognizer(beam=a.beam)
m2 = load_second_model(SECOND_MODEL, len(rec.token_list), rec.train_args)
base1 = {k: v.clone() for k, v in rec.model.state_dict().items()}
base2 = {k: v.clone() for k, v in m2.state_dict().items()}
bs_ens, set2 = build_beam_search(rec, m2, 0.5)


def data_for(actor):
    tr, te = [], []
    for p in sorted(glob.glob(f'/home/user/data/cremad_adapt_crops/{actor}_*_XX.npy')):
        s = os.path.basename(p).split('_')[1]
        (tr if s in TRAIN else te).append((np.load(p), SENT[s]))
    return tr, te


def evaluate(test, ens):
    hyps = []
    with torch.no_grad():
        for c, _ in test:
            x = rec.normalize(c)
            e1 = rec.model.encoder(x.unsqueeze(0), None)[0].squeeze(0)
            if ens:
                set2(m2.encoder(x.unsqueeze(0), None)[0].squeeze(0)); hy = bs_ens(e1)
            else:
                hy = rec.beam_search(e1)
            hyps.append(rec.tokens_to_text(hy[0].yseq.tolist()) if hy else '')
    return round(jiwer.wer([r for _, r in test], [h or '<e>' for h in hyps]), 4)


def log(**kw):
    print(json.dumps(kw), flush=True)
    with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(dict(tag='adapt_ensemble', **kw)) + '\n')


for actor in a.actors.split(','):
    tr, te = data_for(actor)
    rec.model.load_state_dict(base1); m2.load_state_dict(base2)
    log(actor=actor, config='base_m1', n_adapt=len(tr), n_test=len(te), wer=evaluate(te, False))
    log(actor=actor, config='base_ens', wer=evaluate(te, True))
    t0 = time.time(); adapt(rec, tr, log=lambda *_: None)
    log(actor=actor, config='adapt1_m1', wer=evaluate(te, False), minutes=round((time.time() - t0) / 60, 1))
    log(actor=actor, config='adapt1_ens', wer=evaluate(te, True))
    main = rec.model; rec.model = m2
    try:
        adapt(rec, tr, log=lambda *_: None)
    finally:
        rec.model = main
    log(actor=actor, config='adapt12_ens', wer=evaluate(te, True))
