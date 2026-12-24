"""Does the personal word list still work, and do the "Not sure" limits still fit, with less of the search's language model?

  python eval/r6_lm_weight_words.py [--weights 0.3,0.15]      LRS3 test rows 300-499, both models, as the app searches

The list is eval/vocab_bias.py's: every rare word of these sentences plus as many rare words from others. 'absent' lists only
the others, so any harm is seen. Resumable; needs the cached encoder outputs of eval/ensemble_eval.py."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, sentencepiece as spm, torch
from eval.bench import load_clips
from hush import quality
from hush.adapt import normalize_text as norm
from hush.bias import SPM
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer
from hush.trainer import word_errors

ap = argparse.ArgumentParser(); ap.add_argument('--weights', default='0.3,0.15'); ap.add_argument('--out', default='/home/user/data/r6/lm_weight_words.jsonl'); a = ap.parse_args()
sp = spm.SentencePieceProcessor(model_file=SPM)
B, A = ([r.strip() for _, r in load_clips(200, k)] for k in (300, 0))
rare = lambda refs: sorted({w for r in refs for w in r.split() if len(sp.encode(w)) >= 2 and len(w) > 3})
target = rare(B); absent = [w for w in rare(A) if w not in set(target)][:len(target)]
W, LISTS = [float(w) for w in a.weights.split(',')], dict(none=[], listed=target + absent, absent=absent)
done = {(r['i'], r['w'], r['list']): r for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else {}
c = torch.load('/home/user/data/enc2_cache_300_200.pt'); E = list(zip(c['e1'], c['e2'])); rec = None
for w in W:
    for name, words in LISTS.items():
        miss = [i for i in range(len(E)) if (i, w, name) not in done]
        if not miss: continue
        if rec is None:
            rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True); rec.depth = 8.0
        rec.cfg['lm_weight'] = w; rec.set_vocabulary(words, 1.0); rec.beam_search.weights['lm'] = w
        with open(a.out, 'a') as f, torch.no_grad():
            for i in miss:
                nb = rec.decode(tuple(x.float() for x in E[i]), 5); h = nb[0] if nb else None
                r = done[i, w, name] = dict(i=i, w=w, list=name, read=norm(h['text']) if h else '', conf=quality.confidence(h) if h else -9.0)
                f.write(json.dumps(r) + '\n'); f.flush()
                print(f'\r{w} {name} {i + 1}/{len(E)} ', end='', file=sys.stderr, flush=True)
ref = [norm(r) for r in B]; n = np.array([len(r.split()) for r in ref]); T = {norm(w) for w in target}; rng = np.random.default_rng(0)
J = rng.integers(0, len(E), (5000, len(E)))
def row(w, name): return [done[i, w, name] for i in range(len(E))]
def err(w, name): return np.array([word_errors(ref[i], r['read']) for i, r in enumerate(row(w, name))])
def hits(w, name): return np.array([[sum(x in T and x in r['read'].split() for x in ref[i].split()), sum(x in T for x in ref[i].split())] for i, r in enumerate(row(w, name))])
for w in W:
    for name in LISTS:
        e, h, d = err(w, name), hits(w, name), err(w, name) - err(W[0], name)
        lo, hi = np.percentile(100 * d[J].sum(1) / n[J].sum(1), [2.5, 97.5])
        print(f'weight {w:<5} list {name:<7} {100 * e.sum() / n.sum():5.1f}% of words wrong ({100 * d.sum() / n.sum():+.1f}, {lo:+.1f} to {hi:+.1f} against {W[0]}), rare words right {h[:, 0].sum()}/{h[:, 1].sum()} = {100 * h[:, 0].sum() / h[:, 1].sum():.1f}%')
    conf, e = np.array([r['conf'] for r in row(w, 'none')]), err(w, 'none')
    for lim, k in ((quality.LOW_CONF, 'LOW_CONF'), (quality.MID_CONF, 'MID_CONF')):
        u = conf < lim; print(f'  below {k} {lim}: {u.mean():.1%} of sentences, {100 * e[u].sum() / n[u].sum():.0f}% of their words wrong, the others {100 * e[~u].sum() / n[~u].sum():.0f}%')
