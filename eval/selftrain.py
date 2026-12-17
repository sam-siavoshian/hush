"""Can Hush learn from use without corrections? Per CREMA-D actor (split as adapt_sweep.py): recognize the 31
adaptation clips with the original model, train on its OWN guesses (no ground truth), test on the other sentences.
'all' trains on every guess; 'confident' only on guesses above a confidence threshold. Main model, beam 10, so
the numbers compare with adapt_ensemble.py (base_m1 / adapt1_m1)."""
import sys, os, glob, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from hush.recognizer import Recognizer
from hush.adapt import adapt
from hush.quality import confidence, MID_CONF, LOW_CONF
from eval.e2e_cremad import SENT

TRAIN = {'IEO', 'TIE', 'IOM', 'IWW', 'TAI', 'MTI'}
ap = argparse.ArgumentParser(); ap.add_argument('--actors', default='1015,1085,1048'); ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--configs', default='all,confident_low,confident_mid'); a = ap.parse_args(); torch.set_num_threads(a.threads)
rec = Recognizer(beam=10)
base = {k: v.clone() for k, v in rec.model.state_dict().items()}


def data_for(actor):
    tr, te = [], []
    for p in sorted(glob.glob(f'/home/user/data/cremad_adapt_crops/{actor}_*_XX.npy')):
        s = os.path.basename(p).split('_')[1]
        (tr if s in TRAIN else te).append((np.load(p), SENT[s]))
    return tr, te


def wer(test):
    with torch.no_grad():
        return round(jiwer.wer([r for _, r in test], [rec(c, 1)[0]['text'] or '<e>' for c, _ in test]), 4)


for actor in a.actors.split(','):
    tr, te = data_for(actor)
    rec.model.load_state_dict(base)
    with torch.no_grad():
        guesses = [rec(c, 1)[0] for c, _ in tr]
    pseudo_wer = jiwer.wer([r for _, r in tr], [g['text'] or '<e>' for g in guesses])
    for name in a.configs.split(','):
        thr = {'all': -1e9, 'confident_low': LOW_CONF, 'confident_mid': MID_CONF}[name]
        pairs = [(c, g['text']) for (c, _), g in zip(tr, guesses) if g['text'] and confidence(g) >= thr]
        kept = [(r, g['text']) for (_, r), g in zip(tr, guesses) if g['text'] and confidence(g) >= thr]
        rec.model.load_state_dict(base); t0 = time.time()
        adapt(rec, pairs, log=lambda *_: None)
        out = dict(actor=actor, config=name, n_used=len(pairs), label_wer=round(jiwer.wer([r for r, _ in kept], [h for _, h in kept]), 3),
                   all_guesses_wer=round(pseudo_wer, 3), wer=wer(te), minutes=round((time.time() - t0) / 60, 1))
        print(json.dumps(out), flush=True)
        with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(dict(tag='selftrain', **out)) + '\n')
