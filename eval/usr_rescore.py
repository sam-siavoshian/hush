"""Does USR 2.0 (Haliassos et al. 2026, github.com/ahaliassos/usr2) help Hush, as an N-best rescorer or as a second
source of candidates? Measured, not integrated into the app.

Data sets: 'A' = LRS3 test clips 0-199, 'B' = clips 300-499 (eval/usr_clips.py), or any directory of
<name>.npy (uint8 (T,96,96) mouth crops at 25 fps, like ~/.hush/calib) + <name>.txt (what was said).

Steps (each caches to /home/user/data/usr/<data>/; all resume after a crash; one model per process to keep memory low):
  hush   Hush's production n-best (two models voting, beam 20, 8-bit decoders, top 10)  [A/B: eval/usr_nbest.py]
  usr    USR encoder once per clip; USR attention+CTC log-likelihoods of every Hush candidate; USR's own beam
         search n-best (beam 20, ctc 0.1, top 10) and its scores
  hushtf Hush's teacher-forced scores (eval/hush_tf.py) of every candidate in the union of both n-best lists
  tune   A<->B two-fold: weights tuned on one split, tested on the other. Reports Hush top-1, rescored Hush n-best,
         USR's own top-1, union oracle and rescored union. Saves weights tuned on A+B for `apply`.
  apply  Score a directory data set with the A+B weights (the zero-shot test on a person's own clips).

  python eval/usr_rescore.py usr    --data A --size baseplus --ckpt /home/user/data/usr/ckpt/baseplus_fp16.pth
  python eval/usr_rescore.py hushtf --data A --size baseplus
  python eval/usr_rescore.py tune   --size baseplus
  python eval/usr_rescore.py apply  --data ~/.hush/calib --size baseplus --ckpt ...   (runs the missing steps)
  python eval/usr_rescore.py sanity --size baseplus --ckpt ... --n 30     USR alone on split A (expect WER ~0.2-0.3)
  python eval/usr_rescore.py timing --size huge                           speed with random weights (no checkpoint)
Score: new = w_h * hush + w_att * usr_att + w_ctc * usr_ctc + w_len * n_words  (usr_* optionally / (tokens+1)).
WER is corpus level: total word edits / total reference words (hush.trainer.word_errors).
"""
import sys, os, json, time, argparse, itertools, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from hush.trainer import word_errors

D = '/home/user/data/usr'
LRS3 = {'A': (0, 200), 'B': (300, 200)}
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'usr_rescore.log')
NBEST = 10


def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')


def wer(refs, hyps):
    return sum(word_errors(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r.split()) for r in refs))


def norm_text(t):
    from hush.adapt import normalize_text
    return normalize_text(t).upper()


# ---------------------------------------------------------------- data
def tag(data):
    return data if data in LRS3 else 'dir_' + os.path.basename(os.path.abspath(os.path.expanduser(data)).rstrip('/'))


def clips(data):
    """[(id, crops uint8 (T,96,96), reference text)]"""
    if data in LRS3:
        from eval.usr_clips import load
        off = LRS3[data][0]
        return [(off + j, v, ref.strip()) for j, (v, ref) in enumerate(load(data))]
    d = os.path.expanduser(data); out = []
    for p in sorted(glob.glob(os.path.join(d, '*.npy'))):
        t = p[:-4] + '.txt'
        if os.path.exists(t):
            out.append((os.path.basename(p)[:-4], np.load(p), norm_text(open(t).read())))
    return out


def path(data, name):
    d = os.path.join(D, tag(data)); os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def read_jsonl(p):
    out = {}
    if os.path.exists(p):
        for l in open(p):
            try: r = json.loads(l)
            except ValueError: continue  # torn last line after a crash
            out[r['i']] = r
    return out


def hush_nbest_file(data):
    if data in LRS3:
        off, n = LRS3[data]; return f'{D}/nbest_prod_{off}_{n}.jsonl'
    return path(data, 'nbest_hush.jsonl')


def load_hush(data, strict=True):
    rows = read_jsonl(hush_nbest_file(data))
    if strict:
        miss = [c[0] for c in clips(data) if c[0] not in rows]
        assert not miss, f'{data}: {len(miss)} clips without a Hush n-best; run the hush step'
    return rows


def recognizer():
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    return Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True)


# ---------------------------------------------------------------- steps
def step_hush(a):
    out = hush_nbest_file(a.data); done = read_jsonl(out); rec = None
    with open(out, 'a') as f:
        for i, v, ref in clips(a.data):
            if i in done: continue
            rec = rec or recognizer()
            t0 = time.time(); nb = rec(v, nbest=NBEST)
            f.write(json.dumps(dict(i=i, ref=ref, nbest=nb, sec=round(time.time() - t0, 2), frames=len(v))) + '\n'); f.flush()
            print(i, round(time.time() - t0, 1), ref, '|', nb[0]['text'] if nb else '', flush=True)


def step_usr(a):
    from eval.usr2_model import USR
    from hush.recognizer import Recognizer
    hush = load_hush(a.data, strict=False); out = path(a.data, f'usr_{a.size}.jsonl'); done = read_jsonl(out)
    todo = [c for c in clips(a.data) if c[0] not in done and c[0] in hush][:a.limit or None]
    if not todo: return
    t = time.time(); usr = USR(a.ckpt, a.size); log(f'[{a.size}] USR loaded in {time.time() - t:.1f}s')
    with open(out, 'a') as f:
        for i, v, ref in todo:
            t0 = time.time(); enc = usr.encode(Recognizer.normalize(v)); t1 = time.time()
            hc = [h['text'] for h in hush[i]['nbest']]
            hs = usr.score(enc, hc) if hc else ([], [], [])
            t2 = time.time()
            own = usr.nbest(enc, beam=a.beam, n=NBEST); t3 = time.time()
            us = usr.score(enc, own) if own else ([], [], [])
            f.write(json.dumps(dict(i=i, hush_att=hs[0], hush_ctc=hs[1], hush_ntok=hs[2], usr_texts=own, usr_att=us[0], usr_ctc=us[1],
                                    usr_ntok=us[2], enc_s=round(t1 - t0, 3), score_s=round(t2 - t1, 3), beam_s=round(t3 - t2, 3), frames=len(v))) + '\n'); f.flush()
            print(i, f'enc {t1 - t0:.2f}s score {t2 - t1:.2f}s own-beam {t3 - t2:.2f}s |', ref, '| USR:', own[0] if own else '', flush=True)


def step_hushtf(a):
    from eval.hush_tf import HushTF
    hush = load_hush(a.data, strict=False); us = read_jsonl(path(a.data, f'usr_{a.size}.jsonl'))
    out = path(a.data, f'hushtf_{a.size}.jsonl'); done = read_jsonl(out); tf = None
    with open(out, 'a') as f:
        for i, v, ref in clips(a.data):
            if i in done or i not in us: continue
            if tf is None: tf = HushTF(recognizer())
            texts = list(dict.fromkeys([h['text'] for h in hush[i]['nbest']] + us[i]['usr_texts']))
            texts = [t for t in texts if t.strip()]
            t0 = time.time(); s = tf.score(tf.rec.encode(v), texts) if texts else []
            f.write(json.dumps(dict(i=i, scores={t: x for t, x in zip(texts, s)}, sec=round(time.time() - t0, 2))) + '\n'); f.flush()
            print(i, round(time.time() - t0, 2), flush=True)


# ---------------------------------------------------------------- scoring
def features(data, size):
    """Per clip: ref, Hush candidates (beam score), union candidates (teacher-forced Hush score), USR's own top-1."""
    hush = load_hush(data, strict=False); us = read_jsonl(path(data, f'usr_{size}.jsonl')); tf = read_jsonl(path(data, f'hushtf_{size}.jsonl'))
    rows = []
    for i, v, ref in clips(data):
        h, u = hush.get(i), us.get(i)
        if u is None or h is None: continue
        cand = [dict(text=x['text'], hush=x['score'], att=at, ctc=ct, ntok=nt, nw=len(x['text'].split()))
                for x, at, ct, nt in zip(h['nbest'], u['hush_att'], u['hush_ctc'], u['hush_ntok'])]
        un = None
        if i in tf:
            usr_s = {t: (at, ct, nt) for t, at, ct, nt in zip(u['usr_texts'], u['usr_att'], u['usr_ctc'], u['usr_ntok'])}
            hus_s = {c['text']: (c['att'], c['ctc'], c['ntok']) for c in cand}
            un = []
            for t, s in tf[i]['scores'].items():
                at, ct, nt = hus_s.get(t) or usr_s[t]
                un.append(dict(text=t, hush=s['total'], att=at, ctc=ct, ntok=nt, nw=len(t.split())))
        rows.append(dict(i=i, ref=ref, hush=cand, union=un, usr_top=u['usr_texts'][0] if u['usr_texts'] else '',
                         t=(u['enc_s'], u['score_s'], u['beam_s'], u['frames'])))
    return rows


def pick(rows, g, key='hush'):
    w_h, w_att, w_ctc, w_len, norm = g; out = []
    for r in rows:
        c = r[key]
        if not c: out.append(''); continue
        def f(h):
            u = w_att * h['att'] + w_ctc * h['ctc']
            if norm: u = u / (h['ntok'] + 1)
            return w_h * h['hush'] + u + w_len * h['nw']
        out.append(max(c, key=f)['text'])
    return out


GRIDS = {
    'raw': list(itertools.product([1.0], [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], [0, 0.05, 0.1, 0.2, 0.3, 0.5], [-1, -0.5, 0, 0.5, 1, 2], [False])),
    'len-normalised': list(itertools.product([1.0], [0, 1, 2, 4, 8, 16], [0, 0.5, 1, 2, 4], [-1, -0.5, 0, 0.5, 1, 2], [True])),
    'usr only': list(itertools.product([0.0], [1.0], [0, 0.1, 0.3, 0.5, 1.0], [-1, -0.5, 0, 0.5, 1, 2], [False])),
}


def tune(a):
    S = {k: features(k, a.size) for k in LRS3}
    have_union = all(r['union'] is not None for k in S for r in S[k])
    refs = {k: [r['ref'] for r in S[k]] for k in S}
    pooled = lambda d: wer(refs['A'] + refs['B'], d['A'] + d['B'])
    line = lambda name, d, extra='': log(f'{name:<44} A {wer(refs["A"], d["A"]):.4f}  B {wer(refs["B"], d["B"]):.4f}  pooled {pooled(d):.4f}{extra}')
    top1 = {k: [r['hush'][0]['text'] if r['hush'] else '' for r in S[k]] for k in S}
    orac = lambda key: {k: [min((c['text'] for c in r[key]), key=lambda t: word_errors(r['ref'], t)) if r[key] else '' for r in S[k]] for k in S}
    log(f'\n===== USR 2.0 {a.size} with Hush (production: 2 models, beam 20, 8-bit), LRS3 test A=0-199 ({len(S["A"])}), B=300-499 ({len(S["B"])}) =====')
    line('Hush top-1 (baseline)', top1)
    line('USR alone, own beam top-1', {k: [r['usr_top'] for r in S[k]] for k in S})
    line('Oracle of Hush top-10', orac('hush'))
    if have_union:
        line('Oracle of union (Hush top-10 + USR top-10)', orac('union'))
    best = {}
    for key in ['hush'] + (['union'] if have_union else []):
        for gname, grid in GRIDS.items():
            test, params = {}, {}
            for tr, te in (('A', 'B'), ('B', 'A')):
                g = min(grid, key=lambda g: wer(refs[tr], pick(S[tr], g, key))); test[te] = pick(S[te], g, key); params[te] = g
            b = sum(word_errors(r, h) < word_errors(r, t) for k in S for r, h, t in zip(refs[k], test[k], top1[k]))
            w = sum(word_errors(r, h) > word_errors(r, t) for k in S for r, h, t in zip(refs[k], test[k], top1[k]))
            ch = sum(h != t for k in S for h, t in zip(test[k], top1[k]))
            name = f'rescored {"Hush n-best" if key == "hush" else "union"} ({gname})'
            line(name, test, f'   changed {ch}, better {b}, worse {w}; weights (w_h,w_att,w_ctc,w_len,norm) tuned on B->A {params["A"]}, A->B {params["B"]}')
            allrows = S['A'] + S['B']
            gall = min(grid, key=lambda g: wer(refs['A'] + refs['B'], pick(allrows, g, key)))
            best[f'{key}|{gname}'] = dict(weights=gall, twofold_pooled=pooled(test))
    t = np.array([r['t'] for k in S for r in S[k]], dtype=float)
    log(f'timing ({a.size}, {a.threads} threads, CPU shared with another job): encoder {t[:, 0].mean():.2f}s, scoring 10 Hush hyps '
        f'{t[:, 1].mean():.2f}s, USR own beam search {t[:, 2].mean():.2f}s per sentence (mean {t[:, 3].mean() / 25:.1f}s of video)')
    json.dump(best, open(path('A', f'weights_{a.size}.json'), 'w'), indent=1)


def apply(a):
    """Zero-shot on a directory of crops: weights tuned on all of LRS3 A+B."""
    step_hush(a)
    if a.ckpt:
        step_usr(a); step_hushtf(a)
    best = json.load(open(path('A', f'weights_{a.size}.json')))
    rows = features(a.data, a.size); refs = [r['ref'] for r in rows]
    log(f'\n===== {a.data}: {len(rows)} clips, USR {a.size}, weights tuned on LRS3 A+B =====')
    log(f'{"Hush top-1":<40} WER {wer(refs, [r["hush"][0]["text"] if r["hush"] else "" for r in rows]):.4f}')
    log(f'{"USR alone top-1":<40} WER {wer(refs, [r["usr_top"] for r in rows]):.4f}')
    for k, v in best.items():
        key, g = k.split('|')[0], tuple(v['weights'])
        if key == 'union' and any(r['union'] is None for r in rows): continue
        log(f'{k:<40} WER {wer(refs, pick(rows, g, key)):.4f}   weights {g}')


def sanity(a):
    from eval.usr2_model import USR
    from hush.recognizer import Recognizer
    usr = USR(a.ckpt, a.size); refs, hyps = [], []
    for i, v, ref in clips('A')[:a.n]:
        t = time.time(); hyp = (usr.nbest(usr.encode(Recognizer.normalize(v)), beam=a.beam, n=1) or [''])[0]
        refs.append(ref); hyps.append(hyp); print(f'{time.time() - t:.1f}s REF {ref}\n      HYP {hyp}', flush=True)
    log(f'[{a.size}] sanity: USR alone (beam {a.beam}, ctc 0.1, no LM), split A first {a.n}: WER {wer(refs, hyps):.3f}')


def timing(a):
    """Encoder + scoring 10 hypotheses + own beam search, with random weights of the right size (no checkpoint)."""
    from eval.usr2_model import USR
    from hush.recognizer import Recognizer
    usr = USR(None, a.size); hush = load_hush('A', strict=False)
    te, ts, fr = [], [], []
    for i, v, _ in clips('A')[:a.n]:
        if i not in hush: continue
        t0 = time.time(); enc = usr.encode(Recognizer.normalize(v)); t1 = time.time()
        usr.score(enc, [h['text'] for h in hush[i]['nbest']] or ['A']); t2 = time.time()
        te.append(t1 - t0); ts.append(t2 - t1); fr.append(len(v))
    log(f'[{a.size}] timing, {torch.get_num_threads()} threads, {len(te)} clips of mean {np.mean(fr) / 25:.1f}s video (random weights, '
        f'shared CPU): encoder {np.mean(te[1:]):.2f}s, scoring 10 hyps {np.mean(ts[1:]):.2f}s per sentence')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['hush', 'usr', 'hushtf', 'tune', 'apply', 'sanity', 'timing'])
    ap.add_argument('--data', default='A'); ap.add_argument('--ckpt'); ap.add_argument('--size', default='baseplus')
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--beam', type=int, default=20); ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--limit', type=int, default=0, help='usr step: at most this many clips (0 = all)')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    dict(hush=step_hush, usr=step_usr, hushtf=step_hushtf, tune=tune, apply=apply, sanity=sanity, timing=timing)[a.step](a)
