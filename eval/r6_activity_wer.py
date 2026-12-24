"""The final text: the 15 CREMA-D test speakers hands-free, takes cut by today's rule or the learned detector, read by
both lip models as the app does (beam 20). Paused and natural streams.  python eval/r6_activity_wer.py run|report [kind ...]
SET=text15: 15 speakers that version 2 of the detector never saw in training or validation (version 1 did), and version 2 (`prepare` first)."""
import os, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L, r6_activity_lib as A, r6_activity_events as E, seg_hf as S
COND = {'rule': ('rule', {}), 'frozen': ('geo_s0', dict(stop_after_s=.7, rest=0.)), 'frozen+1.0s': ('geo_s0', dict(stop_after_s=.7, rest=0.))}
PRE = {'frozen+1.0s': 30}   # camera frames kept from before the start (18 otherwise); not back into the take before

SPS = A.SP15
if os.environ.get('SET') == 'text15':
    import glob, json
    SPS = A.TEXT15; L.DATA = '/home/user/data/bound_text'; L.TAKES = L.DATA + '/takes'; os.makedirs(L.TAKES, exist_ok=True)
    CLIPS = sorted(os.path.basename(f)[:-4] for s_ in SPS for f in glob.glob(f'/home/user/data/cremad_all/{s_}_*_NEU_XX.flv')); L.cremad_clips = lambda: [(k, SENT[k.split('_')[1]]) for k in CLIPS]
    from eval.roi_common import SENT
    COND = {'rule': ('rule', {}), 'v2': ('v2_s1', dict(on=1.0, off=0.0, stop_after_s=.7, rest=0.))}; PRE = {'v2': 30}


def prepare():
    """Mouth patches and sentence boundaries, made exactly as for the other 15 (bound_prep, bound_align)."""
    from eval import bound_prep as P, bound_align as B; from eval.roi_common import read_frames; from faster_whisper import WhisperModel
    m = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=2); al = {}
    for sp in SPS:
        ks = [k for k in CLIPS if k[:4] == sp]; Z = {k: np.load(f'{A.OUT}/cremad/{k}.npz') for k in ks}; w, h = [int(x) for x in Z[ks[0]]['size']]; box = P.union([P.crop_box(Z[k]['lm']) for k in ks], w, h)
        for k in ks:
            f = f'/home/user/data/cremad_all/{k}.flv'; fr, fps = read_frames(f, gray=True); lm = Z[k]['lm']; n = min(len(fr), len(lm)); np.savez_compressed(f'{L.TAKES}/{k}.npz', patch=P.patches(fr[:n], box), lm=P.shift(lm[:n], box), fps=fps, box=np.array(box))
            x = B.audio(f); q = [[v.word.strip(), v.start, v.end] for g in m.transcribe(x, language='en', beam_size=5, condition_on_previous_text=False, word_timestamps=True)[0] for v in g.words]
            on, off, _ = B.refine(B.envelope(x), q[0][1], q[0][2], q[-1][1], q[-1][2]) if q else (0.0, len(x) / 16000, 0); al[k] = dict(on=round(on, 3), off=round(min(off, len(x) / 16000), 3), dur=round(len(x) / 16000, 3))
        print(sp, len(ks), flush=True)
    json.dump(al, open(f'{L.DATA}/align.json', 'w'))


def run(kinds):
    res = L.Results('r6act'); rec = None
    for sp in SPS:
        for kind in kinds:
            s = None; cache = {}
            for c, (tag, kw) in COND.items():
                key = f'{kind}:{c}'
                if res.has(sp, key): continue
                s = s or S.stream_of(sp, kind); rec = rec or L.make_rec(threads=int(os.environ.get('T', 2))); act = E.maker(tag, **kw)()
                act = E.with_bs(act) if hasattr(act, 'net') else act; out = []; last = -1
                for g in L.handsfree_segments(s, act, preroll=PRE.get(c, 18), tail_s=0.3):
                    if g['dropped']: continue
                    g['i0'] = max(g['i0'], last + 1) if c in PRE else g['i0']; last = g['i1']; k = g['i0'], g['i1']; cache[k] = cache.get(k) or L.read_take(rec, s, np.arange(g['i0'], g['i1'] + 1)); out.append(dict(cache[k], t0=float(s.ts[g['i0']]), t1=float(s.ts[g['i1']]), t_stop=float(g['t_stop'])))
                refs = [x['ref'] for x in s.sents]; err = L.sentence_errors(refs, [r['hyp'] for r in out])
                hyp = ' '.join(r['hyp'] for r in out).split(); fl = edge(refs, hyp)
                res.put(sp, key, takes=out, err=err, nw=[len(r.split()) for r in refs], edge=fl, sents=[[x['on'], x['off']] for x in s.sents]); print(sp, key, sum(err), flush=True)


def edge(refs, hyp):
    """Per sentence: was its first word lost or misread, its last word."""
    import difflib
    ref = [w for r in refs for w in r.split()]; ok = np.zeros(len(ref), bool)
    for a, _, n in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks(): ok[a:a + n] = True
    o, i = [], 0
    for r in refs: n = len(r.split()); o.append([int(not ok[i]), int(not ok[i + n - 1])]); i += n
    return o


def report(kinds):
    from hush import quality
    res = L.Results('r6act')
    for kind in kinds:
        sps = [s for s in SPS if all(res.has(s, f'{kind}:{c}') for c in COND)]
        if not sps: continue
        R = {c: [res.get(s, f'{kind}:{c}') for s in sps] for c in COND}; A.log(f'\n== final text, {kind} streams, both lip models: {len(sps)} speakers, {sum(len(r["nw"]) for r in R["rule"])} sentences')
        for c in COND:
            e, n = sum(sum(r['err']) for r in R[c]), sum(sum(r['nw']) for r in R[c]); tk = [t for r in R[c] for t in r['takes']]; ed = np.array([x for r in R[c] for x in r['edge']]); d = []
            for r in R[c]:
                for on, off in r['sents']:   # sound's end -> the take that holds it ends + is read
                    h = [t for t in r['takes'] if t['t0'] <= off <= t['t_stop']]
                    if h: d.append(h[0]['t_stop'] - off + h[0]['sec'])
            A.log(f'   {c:12s} {100 * e / n:5.1f}% of words wrong; first word wrong {ed[:, 0].mean() * 100:.1f}%, last word wrong {ed[:, 1].mean() * 100:.1f}% of sentences; {len(tk)} takes, {sum(t["conf"] < quality.LOW_CONF for t in tk)} "Not sure"; '
                  f'end of the sound to the text: median {np.median(d):.1f} s, 90% {np.percentile(d, 90):.1f} s')
        w = np.array([sum(r['nw']) for r in R['rule']]); i = np.random.default_rng(0).integers(0, len(w), (10000, len(w))); a = np.array([sum(r['err']) for r in R['rule']])
        for c in list(COND)[1:]:
            b = np.array([sum(r['err']) for r in R[c]]); q = (b[i].sum(1) - a[i].sum(1)) / w[i].sum(1) * 100
            A.log(f'   {c} against rule: {(b.sum() - a.sum()) / w.sum() * 100:+.1f} points [{np.percentile(q, 2.5):+.1f}, {np.percentile(q, 97.5):+.1f}] (over speakers), better / worse for {int((b < a).sum())} / {int((b > a).sum())} speakers')


if __name__ == '__main__' and sys.argv[1] == 'prepare': prepare()
elif __name__ == '__main__': (run if sys.argv[1] == 'run' else report)(sys.argv[2:] or ['paused', 'natural'])
