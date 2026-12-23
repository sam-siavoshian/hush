"""Does a map from silent to spoken lip features, learned from sentence pairs, close part of the silent gap? No training.

Uses the clips eval/sonispeech.py already cut (~/.cache/hush-sonispeech); run that first. Then:
  uv run python eval/sonispeech_pairs.py
Two halves: the map is fitted on the 50 pairs of one session and tested on the silent sentences of the other, then the other
way round. Settings were fixed beforehand on simulated data (hush/silent.py: ridge 3). Also prints how this person's silent
mouthing moves compared with their speech. Results are kept, so a stopped run goes on. Original models; never touches ~/.hush."""
import argparse, collections, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

HALVES = ('train_115', 'eval_013')
ARMS = ('as it is', 'shifted (mean)', 'mapped (linear)')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='~/.cache/hush-sonispeech'); a = ap.parse_args(); D = os.path.expanduser(a.dir)
    from hush import silent as S
    from hush.adapt import normalize_text
    from hush.study import text_loss
    from hush.trainer import word_errors
    P = {}
    for h in HALVES:
        by = collections.defaultdict(dict)
        for m in ('voiced', 'silent'):
            f = f'{D}/{m}_{h}.json'
            if not os.path.exists(f): sys.exit(f'{f} is missing. Run eval/sonispeech.py on the zip first.')
            for r in json.load(open(f)):
                if r['file']: by[r['id'], normalize_text(r['text'])][m] = np.load(f'{D}/{r["file"]}')
        P[h] = [(i, t, p['voiced'], p['silent']) for (i, t), p in sorted(by.items()) if len(p) == 2 and t]
        print(f'{h}: {len(P[h])} sentences both ways')
    st = [(S.motion_stats(v), S.motion_stats(s), len(v), len(s)) for h in HALVES for _, _, v, s in P[h]]
    q = lambda x: '{:.2f} (middle half {:.2f} to {:.2f})'.format(*np.percentile(x, [50, 25, 75]))
    move = [f'silent against aloud, same sentence: time x{q([s / v for _, _, v, s in st])}',
            f'  size of mouth movement x{q([s["amp"] / v["amp"] for v, s, _, _ in st])}', f'  speed of movement x{q([s["speed"] / v["speed"] for v, s, _, _ in st])}']
    print('\n'.join(move), flush=True)
    from sonispeech import recognizer
    rec = recognizer(); log = f'{D}/pairs.jsonl'; done = {}
    if os.path.exists(log):
        for l in open(log):
            try: r = json.loads(l); done[r['half'], r['id'], r['arm']] = r
            except ValueError: pass
    for h in HALVES:
        if all((h, i, arm) in done for i, *_ in P[h] for arm in ARMS): continue
        o = HALVES[1 - HALVES.index(h)]; t0 = time.time(); print(f'learning the map on {o} ...', flush=True)
        fv, fs = ([S.frontend_features(rec, p[k]) for p in P[o]] for k in (2, 3)); n = len(fv[0])
        maps = {ARMS[0]: None, **{arm: [S.fit_mode_map([f[k] for f in fs], [f[k] for f in fv], kind) for k in range(n)] for arm, kind in zip(ARMS[1:], ('mean', 'linear'))}}
        with open(log, 'a') as out:
            for c, (i, t, _, s) in enumerate(P[h]):
                f = S.frontend_features(rec, s)
                for arm in ARMS:
                    if (h, i, arm) in done: continue
                    nb = rec.decode(S.encode_mapped(rec, f, maps[arm]), 1); y = normalize_text(nb[0]['text']) if nb else ''
                    r = dict(half=h, id=i, arm=arm, ref=t, read=y, errors=word_errors(t, y), words=len(t.split())); done[h, i, arm] = r; out.write(json.dumps(r) + '\n'); out.flush()
                print(f'\r  {h}: {c + 1}/{len(P[h])} ({time.time() - t0:.0f} s) ', end='', flush=True)
        print()
    print('\n===== Result (paste from here) =====\n' + '\n'.join(move)); rng = np.random.default_rng(0)
    for name, hs in (('both halves', HALVES), *((h, (h,)) for h in HALVES)):
        E = np.array([[done[h, p[0], arm]['errors'] for arm in ARMS] + [len(p[1].split())] for h in hs for p in P[h]], float); g = rng.integers(0, len(E), (5000, len(E))); w = E[:, 3]
        for k, arm in enumerate(ARMS):
            d = E[:, k] - E[:, 0]; b = 100 * d[g].sum(1) / w[g].sum(1)
            print(f'{name}, silent {arm:<16} {100 * E[:, k].sum() / w.sum():5.1f}% of words wrong' + (f'   change {100 * d.sum() / w.sum():+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]' if k else f'   ({len(E)} sentences)'))
    lv, ls = (np.array([text_loss(rec, p[k], p[1]) for h in HALVES for p in P[h]]) for k in (2, 3))
    print(f'loss of the true sentence per word piece: aloud {np.nanmean(lv):.2f}, silent {np.nanmean(ls):.2f}\nOne speaker: the intervals cover sentences, not people.\n===== to here =====')


if __name__ == '__main__':
    main()
