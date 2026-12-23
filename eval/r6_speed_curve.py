"""Words wrong against seconds, for different ways to spend the search's time. Search only; encoder outputs are cached.

    python eval/r6_speed_curve.py encode                                 # once: open benchmark dev clips -> encoder outputs
    python eval/r6_speed_curve.py run beam=20 beam=40 beam=20,margin=8 beam=20,w2=0.4,lm=0.4 ... [--set open] [--shard 0/4] [--threads 1]
    python eval/r6_speed_curve.py time beam=20 beam=40 ...               # seconds on all cores, settings taking turns
    python eval/r6_speed_curve.py table [--base beam=20]

Settings: beam, margin (drop hypotheses this much below the best), pre (pieces looked at per hypothesis, x beam), w2 (second
model's share), ctc, lm, pen (points per piece), k (pieces per hypothesis, absolute; instead of pre), enc8 (8-bit conformers: encode --enc8 first). 8-bit, as the app on x86.
"""
import argparse, collections, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_speed_data import D, load, encoded
OB = os.environ.get('OPENBENCH_REPO', '/home/user/ob'); RUNS = f'{D}/speed/curve'; ENC = f'{D}/speed/open'


def clips(which):
    """[(id, speaker, reference, encoder outputs)]"""
    if which == 'open':
        return [(c['id'], c['speaker'], c['text'], f'{ENC}/{c["id"]}.pt') for c in map(json.loads, open(f'{OB}/eval/openbench/dev.jsonl')) if os.path.exists(f'{ENC}/{c["id"]}.pt')]
    return [(n, n.split('_')[0], r, f'{D}/speed/{n}.enc.pt') for n, k, c, r in load(which)]


def setting(rec, text):
    import hush.beam as B
    s = dict(beam=20, margin=np.inf, pre=1.5, w2=0.5, ctc=0.1, lm=0.3, pen=0.0); s.update({k: float(v) for k, v in (q.split('=') for q in text.split(','))})
    bs = rec.beam_search; bs.beam_size = int(s['beam']); bs.pre_beam_size = int(s.get('k', s['pre'] * s['beam']))
    d, c, w = 1 - s['ctc'], s['ctc'], s['w2']
    bs.weights.update(decoder=d * (1 - w), decoder2=d * w, ctc=c * (1 - w), ctc2=c * w, lm=s['lm'])
    B.FastBeamSearch.margin, B.FastBeamSearch.depth = s['margin'], s.get('depth', np.inf); return s


def norm(t):
    sys.path.insert(1, OB)
    import importlib.util as u
    global _N
    if '_N' not in globals():
        q = u.spec_from_file_location('ob', f'{OB}/eval/openbench.py'); _N = u.module_from_spec(q); q.loader.exec_module(_N)
    return _N


def recognizer():
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    return Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True)


def read(which):
    out = collections.defaultdict(dict)
    for f in glob.glob(f'{RUNS}/{which}.*.jsonl'):
        for l in open(f):
            r = json.loads(l); out[r['s']][r['id']] = r
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('settings', nargs='*'); ap.add_argument('--set', default='open')
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--base', default='beam=20'); ap.add_argument('--stride', type=int, default=1); ap.add_argument('--enc8', action='store_true')
    ap.add_argument('--only', default='', help='table: clip ids in this file'); ap.add_argument('--but', default='', help='table: not those in this file')
    ap.add_argument('--part', default='', help="table: 'new' = dev speakers added after these settings were chosen (openbench.only)")
    a = ap.parse_args(); torch.set_num_threads(a.threads); i, n = map(int, a.shard.split('/')); os.makedirs(RUNS, exist_ok=True); os.makedirs(ENC, exist_ok=True)
    if a.step == 'encode':
        rec = recognizer()
        if a.enc8:                               # conformer layers of both encoders in 8 bits too
            from eval.r6_speed_enc import q8
            ENC += '8'; os.makedirs(ENC, exist_ok=True)
            for m in rec.models(): m.encoder = q8(m.encoder, True)
        todo = [json.loads(l)['id'] for l in open(f'{OB}/eval/openbench/dev.jsonl')]
        for c in todo[i::n]:
            f = f'{D}/openbench/clips/{c}.npy'
            if os.path.exists(f) and not os.path.exists(f'{ENC}/{c}.pt'): torch.save(rec.encode(np.load(f)), f'{ENC}/{c}.pt')
    if a.step == 'run':
        rec = recognizer(); have = read(a.set); C = clips(a.set)[::a.stride][i::n]
        with open(f'{RUNS}/{a.set}.{os.getpid()}.jsonl', 'a') as f:
            for s in a.settings:
                setting(rec, s)
                for c, _, _, e in C:
                    if c in have.get(s, {}): continue
                    h = rec.decode(torch.load(e.replace('/open/', '/open8/') if 'enc8' in s else e)); q = rec._fast[2].stats
                    f.write(json.dumps(dict(s=s, id=c, nbest=[(x['text'], round(x['score'], 4)) for x in h], ev=q['evaluated'], steps=q['steps'])) + '\n'); f.flush()
    if a.step == 'time':
        import hush.beam; hush.beam.PARALLEL = False; rec = recognizer(); C = [torch.load(e) for *_, e in clips(a.set)[::a.stride]]; T = {s: [[] for _ in C] for s in a.settings}
        rec.decode(C[0])
        for _ in range(2):
            for j, e in enumerate(C):
                for s in a.settings: setting(rec, s); t = time.perf_counter(); rec.decode(e); T[s][j].append(time.perf_counter() - t)
        old = json.load(open(f'{RUNS}/time.json')) if os.path.exists(f'{RUNS}/time.json') else {}
        old.update({s: round(float(np.mean([min(q) for q in v])), 4) for s, v in T.items()}); json.dump(old, open(f'{RUNS}/time.json', 'w')); print({s: old[s] for s in a.settings})
    if a.step == 'table':
        N = norm(''); runs = read(a.set); C = clips(a.set)[::a.stride]; tm = json.load(open(f'{RUNS}/time.json')) if os.path.exists(f'{RUNS}/time.json') else {}
        ids = lambda f: set(open(f).read().split())
        C = [c for c in C if (not a.only or c[0] in ids(a.only)) and (not a.but or c[0] not in ids(a.but))]
        if a.part: ok = {x['id'] for x in N.only([dict(id=c[0], speaker=c[1]) for c in C], a.part)}; C = [c for c in C if c[0] in ok]
        rows = lambda s: [dict(speaker=sp, words=len(N.normalize(r).split()), err=N.edits(N.normalize(r), N.normalize((runs[s][c]['nbest'] or [['']])[0][0])),
                               oracle=min([N.edits(N.normalize(r), N.normalize(t)) for t, _ in runs[s][c]['nbest']] or [len(r.split())])) for c, sp, r, _ in C]
        full = [s for s in runs if all(c[0] in runs[s] for c in C)]; base = rows(a.base)
        print(f'{len(C)} clips, {sum(r["words"] for r in base)} words, {len({r["speaker"] for r in base})} speakers; change against {a.base}, 95% interval over speakers')
        for s in sorted(full, key=lambda s: tm.get(s, 9)):
            R = rows(s); J = [dict(x, base=b['err']) for x, b in zip(R, base)]; f = lambda x: N.wer(x) - N.wer(x, 'base'); lo, hi = N.boot(J, f)
            ev = np.mean([runs[s][c[0]]['ev'] for c in C])
            print(f'{s:34s} {tm.get(s, float("nan")):6.3f} s  WER {N.wer(R):5.1f}  {f(J):+5.1f} ({lo:+.1f} to {hi:+.1f})  best of 10: {N.wer(R, "oracle"):5.1f}  hypotheses {ev:.0f}')
