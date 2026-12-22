"""Word positions in the recorded clips of every actor from each model's own CTC head (cached for aug_train.py),
and a check of boundary rules against Whisper word times from the audio (eval/bound_align.py; tune actors only,
clips where Whisper's word count equals the reference's).

  flock /home/user/data/locks/heavy.lock python eval/aug_align.py spans     # loads the lip models
  python eval/aug_align.py check                                             # light: compares cut rules
"""
import os, json, argparse
import numpy as np, torch
from aug_lib import *
from aug_splice import word_cuts, cuts_from_spans

ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--n', type=int, default=20); ap.add_argument('--threads', type=int, default=3)
ap.add_argument('--actors', default=','.join(TUNE + TEST)); a = ap.parse_args(); torch.set_num_threads(a.threads)

if a.cmd == 'spans':
    import hush.adapt as A
    for which in ('m1', 'm2'):
        rec = Bare(which); tok = A.Tokenizer(rec.token_list)
        for actor in a.actors.split(','):
            cache = spans_path(actor, which)
            spans = json.load(open(cache)) if os.path.exists(cache) else {}
            for name, c, t in recorded(actor, a.n):
                if name not in spans:
                    spans[name] = word_cuts(rec.model, c, [tok(w) for w in A.normalize_text(t).split()], spans_only=True)
            json.dump(spans, open(cache + '.tmp', 'w')); os.replace(cache + '.tmp', cache)
            print(which, actor, sum(v is not None for v in spans.values()), 'of', len(spans), 'aligned', flush=True)
        del rec
else:
    ref = json.load(open('/home/user/data/bound/align.json'))
    for which in ('m1', 'm2'):
        rel, rows = [], []
        for actor in TUNE:
            spans = json.load(open(spans_path(actor, which)))
            for name, c, t in recorded(actor, a.n):
                w = ref.get(name, {}).get('words', [])
                if spans.get(name) and len(w) == len(spans[name]):
                    rows.append((spans[name], c, w))
                    rel += [((f + l) / 2 - 25 * s) / max(1e-6, 25 * (e - s)) for (f, l), (_, s, e) in zip(spans[name], w)]
        rel = np.array(rel)   # where a word's emissions sit inside its Whisper interval: 0 = start, 1 = end
        log_result(step='align_emission', model=which, words=len(rel), pos_in_word_median=round(float(np.median(rel)), 2), quartiles=[round(float(np.percentile(rel, q)), 2) for q in (25, 75)])
        for pos in (0.25, 0.5, 0.75, 1.0):
            for still in (0, 2, 99):
                err = []
                for sp, c, w in rows:
                    cuts = cuts_from_spans(sp, c, pos=pos, still=still)
                    err += [cuts[i + 1] - 25 * (w[i][2] + w[i + 1][1]) / 2 for i in range(len(w) - 1)]
                err = np.array(err)
                r = dict(step='align', model=which, pos=pos, still=still, boundaries=len(err), mean_frames=round(float(err.mean()), 2),
                         median_abs_frames=round(float(np.median(np.abs(err))), 2), within2=round(float((np.abs(err) <= 2).mean()), 3),
                         within4=round(float((np.abs(err) <= 4).mean()), 3))
                log_result(**r)
