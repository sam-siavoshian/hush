"""Word error rates for r6_opentrain, always on the same clips so that differences are paired.

    python eval/r6_opentrain_eval.py crema                              # fetch CREMA-D clips (ordinary, studio video) once
    python eval/r6_opentrain_eval.py wer --set dev --main runs/a/ema_3000.pt [--second runs/b/ema_3000.pt] [--alpha .5] --tag a
    python eval/r6_opentrain_eval.py compare base a b --set dev         # WER, change, 95% interval over speakers and sentences

Without --second only the first model reads (beam 10, quick, for choosing); with --second X (or --second base) both vote as in the app, beam 20.
"""
import os, sys, json, argparse, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT
import r6_opentrain_data as D


def crema(n=180):
    """Two clips each of 90 CREMA-D actors, from the authors' GitHub (ODbL; evaluation only, stays outside the repository)."""
    import requests, cv2, subprocess, tempfile
    from eval.e2e_cremad import HushPipeline, read_video, SENT
    rng = np.random.default_rng(0); hp = HushPipeline(); out = {}; ks = sorted(SENT)
    for i, actor in enumerate(range(1001, 1092)):
        for s in rng.choice(ks, 2, replace=False):
            name = f'{actor}_{s}_NEU_XX'
            r = requests.get(f'https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash/{name}.flv', timeout=60)
            if r.status_code != 200: continue
            with tempfile.NamedTemporaryFile(suffix='.flv') as f:
                f.write(r.content); f.flush()
                try: fr, fps = read_video(f.name); c = hp.crops(fr, fps)
                except Exception as e: print(name, e); continue
            if c is not None: out['x_' + name] = c; out['t_' + name] = np.array(SENT[s])
    np.savez(f'{OT}/crema.npz', **out); print(len(out) // 2, 'clips')


def items(which, n=0):
    """[(name, speaker, crops, text)]"""
    if which == 'crema':
        z = np.load(f'{OT}/crema.npz'); L = [(k[2:], k[2:6], z[k], str(z['t_' + k[2:]])) for k in sorted(z.files) if k[0] == 'x']
    elif which == 'dev':
        L = [(c['id'], c['talk'], c, c['text']) for c in D.clips('dev')]; rng = np.random.default_rng(2); cnt = {}; keep = []
        for i in rng.permutation(len(L)):
            cnt[L[i][1]] = cnt.get(L[i][1], 0) + 1
            if cnt[L[i][1]] <= 6: keep.append(L[i])
        L = [(a, b, D.crops(c), t) for a, b, c, t in (keep[:n] if n else keep)]
    elif which.startswith('open-'):
        from eval import openbench
        L = [(c['id'], c['speaker'], c['crops'], c['text']) for c in openbench.load(which[5:])]
    return L[:n] if n else L


def apply(model, path, alpha=1.0):
    """Changed weights -> model, or a point between the original (alpha 0) and them (alpha 1)."""
    import torch
    sd = torch.load(path if os.path.isabs(path) else f'{OT}/{path}', map_location='cpu'); own = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in sd.items(): own[k].lerp_(v.float(), alpha)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('tags', nargs='*'); ap.add_argument('--set', default='dev'); ap.add_argument('--main'); ap.add_argument('--second')
    ap.add_argument('--alpha', type=float, default=1.0); ap.add_argument('--tag'); ap.add_argument('--n', type=int, default=0); a = ap.parse_args()
    if a.cmd == 'crema': return crema()
    from hush.adapt import normalize_text
    from hush.trainer import word_errors
    os.makedirs(f'{OT}/hyp', exist_ok=True); path = lambda t: f'{OT}/hyp/{a.set}_{t}.jsonl'
    if a.cmd == 'wer':
        import torch; torch.set_num_threads(int(os.environ.get('THREADS', 4)))
        from hush.recognizer import Recognizer
        from hush.ensemble import SECOND_MODEL
        done = {json.loads(l)['name'] for l in open(path(a.tag))} if os.path.exists(path(a.tag)) else set()
        rec = Recognizer(device='cpu', beam=20 if a.second else 10, second_model=SECOND_MODEL if a.second else None, quantize=True)
        if a.main: apply(rec.model, a.main, a.alpha)
        if a.second and a.second != 'base': apply(rec.model2, a.second, a.alpha)
        t = time.time(); k = 0
        with open(path(a.tag), 'a') as f:
            for name, spk, c, ref in items(a.set, a.n):
                if name in done: continue
                h = (rec(c, nbest=1) or [dict(text='')])[0]['text']; ref, h = normalize_text(ref), normalize_text(h); k += 1
                f.write(json.dumps(dict(name=name, spk=spk, err=word_errors(ref, h), n=len(ref.split()), ref=ref, hyp=h)) + '\n'); f.flush()
        R = [json.loads(l) for l in open(path(a.tag))]
        print(f'{a.set} {a.tag}: WER {100 * sum(r["err"] for r in R) / sum(r["n"] for r in R):.1f}%  ({len(R)} clips, {sum(r["n"] for r in R)} words, {(time.time() - t) / max(k, 1):.2f} s a clip)')
    if a.cmd == 'compare':
        R = {t: {r['name']: r for r in map(json.loads, open(path(t)))} for t in a.tags}; base = a.tags[0]
        names = sorted(set.intersection(*(set(v) for v in R.values()))); n = np.array([R[base][k]['n'] for k in names]); spk = np.array([R[base][k]['spk'] for k in names])
        rng = np.random.default_rng(0); S = sorted(set(spk)); byspk = [np.flatnonzero(spk == s) for s in S]
        for t in a.tags:
            e, b = (np.array([R[x][k]['err'] for k in names]) for x in (t, base)); line = f'{a.set} {t:24s} WER {100 * e.sum() / n.sum():5.1f}%'
            if t != base:
                d = e - b; idx = rng.integers(0, len(names), (4000, len(names))); cs = np.percentile(100 * d[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
                D_, N_ = np.array([d[i].sum() for i in byspk]), np.array([n[i].sum() for i in byspk]); j = rng.integers(0, len(S), (4000, len(S))); cp = np.percentile(100 * D_[j].sum(1) / N_[j].sum(1), [2.5, 97.5])
                line += f'  change {100 * d.sum() / n.sum():+.1f}  sentences [{cs[0]:+.1f}, {cs[1]:+.1f}]  speakers [{cp[0]:+.1f}, {cp[1]:+.1f}]  better/worse {(d < 0).sum()}/{(d > 0).sum()}'
            print(line + (f'   ({len(names)} clips, {len(S)} speakers)' if t == base else ''))


if __name__ == '__main__':
    main()
