"""Less of the search's language model (weight 0.15 instead of 0.3) on speakers and texts that had no part in choosing it.

  python eval/r6_lm_weight.py [--per 50]      MEAD, 6 actors, each sentence once per actor; both models, beam 20; resumable

r6/speed picked 0.15 as the best of 32 settings on open webcam clips. LRS3 cannot settle it: the language model was trained on
TED talks. MEAD's sentences are read from a script (TIMIT and others), so nothing here favours or knows them especially."""
import argparse, glob, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--per', type=int, default=50); ap.add_argument('--weights', default='0.3,0.15'); a = ap.parse_args()
    from hush.adapt import normalize_text as norm
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    from hush.trainer import word_errors
    W = [float(w) for w in a.weights.split(',')]; truth = json.load(open('/home/user/data/voice/truth.json')); out = '/home/user/data/r6/lm_weight.jsonl'
    rank = lambda s: hashlib.sha256(('lm:' + s).encode()).hexdigest(); todo = []
    for who in ('M005', 'M007', 'M009', 'W036', 'W038', 'W040'):
        by = {}
        for f in sorted(glob.glob(f'/home/user/data/mead_crops/{who}/*.npy'), key=rank):
            if os.path.basename(f)[:-4] in truth: by.setdefault(norm(truth[os.path.basename(f)[:-4]]), f)
        todo += [(who, t, f) for t, f in sorted(by.items(), key=lambda x: rank(who + x[0]))[:a.per]]
    done = {(r['file'], r['w']): r for r in map(json.loads, open(out))} if os.path.exists(out) else {}
    if any((f, w) not in done for _, _, f in todo for w in W):
        rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=False); t0 = time.time()
        with open(out, 'a') as log:
            for i, (who, t, f) in enumerate(todo):
                miss = [w for w in W if (f, w) not in done]
                if not miss: continue
                enc = rec.encode(np.load(f))
                for w in miss:
                    rec.beam_search.weights['lm'] = w; nb = [norm(h['text']) for h in rec.decode(enc, 10)] or ['']
                    r = dict(file=f, w=w, who=who, ref=t, read=nb[0], words=len(t.split()), errors=word_errors(t, nb[0]), best10=min(word_errors(t, h) for h in nb))
                    log.write(json.dumps(r) + '\n'); log.flush(); done[f, w] = r
                print(f'\r{i + 1}/{len(todo)}, {(time.time() - t0) / 60:.0f} min', end='', file=sys.stderr, flush=True)
    rng = np.random.default_rng(0); base = [done[f, W[0]] for _, _, f in todo]; n = np.array([r['words'] for r in base]); who = np.array([r['who'] for r in base])
    for w in W:
        r = [done[f, w] for _, _, f in todo]; e = np.array([x['errors'] for x in r]); d = e - np.array([x['errors'] for x in base]); idx = [np.nonzero(who == s)[0] for s in sorted(set(who))]
        boot = []
        for _ in range(5000):                                   # speakers, then their sentences
            j = np.concatenate([rng.choice(idx[k], len(idx[k])) for k in rng.integers(0, len(idx), len(idx))]); boot.append(100 * d[j].sum() / n[j].sum())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f'weight {w}: {100 * e.sum() / n.sum():.1f}% of {n.sum()} words wrong, best of 10 {100 * sum(x["best10"] for x in r) / n.sum():.1f}%, perfect {np.mean(e == 0):.0%}, change {100 * d.sum() / n.sum():+.1f} [{lo:+.1f}, {hi:+.1f}]  '
              + ' '.join(f'{s} {100 * e[i].sum() / n[i].sum():.0f}' for s, i in zip(sorted(set(who)), idx)))
