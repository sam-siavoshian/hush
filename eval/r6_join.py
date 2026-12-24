"""A sentence cut in two by a pause: read both takes together afterwards? Hands-free with today's rule detector.

When a take ends and the next starts within 3 s, the two are also read as one clip, the pause between them cut to 0.6 s
(0.3 s after the first, 0.3 s before the second, as the app keeps it). Then: keep the two texts, always take the joint
one, or let a rule decide. Three kinds of video:
  paused   the paused CREMA-D streams (whole sentences, 1.6 s of rest between them): joining can only do harm
  broken   the same, but every second sentence, drawn at random, is interrupted at a word boundary for 1.0-2.2 s (its last three
           frames there played back and forth): made up, but the words are known. The mouth keeps trembling in such a loop,
           so today's rule mostly does not cut there: the first version of this test, kept for the record
  held     the same interruptions with the mouth held still (one frame repeated): most are cut. Used to choose the rule
  real     real pauses of 0.7-3 s in NASA interviews, the same person going on after it; words from Whisper base.en
Rule chosen on paused + held of the 13 CREMA-D validation speakers, scored on the 15 test speakers and on all interviews
(the detector's training interviews too: nothing here was trained on them for joining).

  python eval/r6_join.py words              # word times of the validation clips (Whisper small.en)
  python eval/r6_join.py read val|test|train paused|broken|held|real      (resumable)
  python eval/r6_join.py report
  LMDIR=_lm15 LMW=0.15 python eval/r6_join.py read val paused|held, then weight   # the same rule with another language-model weight
  python eval/r6_join.py app held|paused 0|1, then app_report  # hush/app.py with --join-pauses, real lip models
"""
import os, sys, json, time, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L, r6_activity_lib as A
from eval.roi_common import SENT

D = '/home/user/data/r6join' + os.environ.get('LMDIR', ''); os.makedirs(D, exist_ok=True); LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_join_results.log')
WITHIN, REST, PAD = 3.0, 1.6, 0.3


def log(s):
    print(s, flush=True); open(LOG, 'a').write(s + '\n')


def speakers(part):
    return A.CREMA_VAL if part == 'val' else A.SP15


def clips(sp):
    import glob
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{A.OUT}/cremad/{sp}_*_NEU_XX.npz') if '.lab' not in f)


def words():
    """on, off and word times, as eval/bound_align.py makes them for the test speakers."""
    from faster_whisper import WhisperModel
    from eval import bound_align as B
    m = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=4); out = {}
    for sp in speakers('val'):
        for k in clips(sp):
            x = B.audio(f'/home/user/data/cremad_all/{k}.flv'); w = [[v.word.strip(), round(v.start, 3), round(v.end, 3)] for g in m.transcribe(x, language='en', beam_size=5, condition_on_previous_text=False, word_timestamps=True)[0] for v in g.words]
            if w: on, off, _ = B.refine(B.envelope(x), w[0][1], w[0][2], w[-1][1], w[-1][2]); out[k] = dict(on=on, off=off, dur=len(x) / 16000, words=w)
    json.dump(out, open(f'{D}/words_val.json', 'w')); print(len(out))


def align(part):
    return json.load(open(f'{D}/words_val.json')) if part == 'val' else json.load(open('/home/user/data/bound/align.json'))


class S:
    """Continuous video of one speaker: per camera frame its time, landmarks and where its picture comes from."""
    def __init__(self, sp, part, broken, held=False):
        al = align(part); r = np.random.default_rng(int(sp)); s = L.Stream(); self.src = []; self.broken = []
        from hush.quality import lip_motion
        for k in clips(sp):
            if k not in al: continue
            z = np.load(f'{A.OUT}/cremad/{k}.npz'); lm, fps = z['lm'], float(z['fps']); n = len(lm); a = al[k]; order = list(range(n)); w = a['words']; brk = broken and r.random() < 0.5 and len(w) >= 4; add = 0
            j = int(r.integers(1, max(2, len(w) - 1))); pause = r.uniform(1.0, 2.2)
            mot = lip_motion([None if np.isnan(l).any() else l for l in lm]); kmax = int(np.clip(n - np.ceil((a['off'] + 0.3) * fps), 3, 10)); kr = min(range(3, kmax + 1), key=lambda q: (round(float(mot[n - q + 1:].mean()), 4), -q))
            need = max(0, int(np.ceil((REST - (n / fps - a['off'])) * fps))); src = list(range(n - kr, n)); loop = src[-2::-1] + src[1:]; order += [loop[i % len(loop)] for i in range(need)]     # as bound_lib.cremad_stream
            if brk:
                b = int(np.clip(round((w[j - 1][2] + w[j][1]) / 2 * fps), 3, n - 3)); add = int(round(pause * fps)); lp = [b] * 4 if held else [b - 1, b - 2, b - 1, b]; order = order[:b + 1] + [lp[i % 4] for i in range(add)] + order[b + 1:]
            s.add(np.zeros((len(order), 1, 1), np.uint8), lm[order], fps, k, SENT[k.split('_')[1]], a['on'], a['off'] + add / fps); self.src += [(k, int(i / fps * 25 + 0.5)) for i in order]; self.broken.append(bool(brk))
        self.s = s.done(); self.crops = {k: np.load(f'{A.OUT}/cremad/{k}.npy') for k in {k for k, _ in self.src}}

    def cut(self, t0, t1):
        t = np.arange(t0, t1 + 1e-6, 0.04); i = np.abs(self.s.ts[None] - t[:, None]).argmin(1) if len(t) < 2000 else None
        return np.stack([self.crops[k][min(c, len(self.crops[k]) - 1)] for k, c in (self.src[j] for j in i)])


class Reader:
    def __init__(self):
        self.rec = L.make_rec(threads=int(os.environ.get('T', 4))); self.set_lm_weight(); self.rec.warm_up(); self.lm = self.rec.beam_search.scorers['lm']; self.eos = len(self.rec.token_list) - 1

    def set_lm_weight(self):
        w = float(os.environ.get('LMW', 0)); bs = self.rec.beam_search
        if w: self.rec.cfg['lm_weight'] = w; bs.weights['lm'] = w; self.rec._fast = None

    def logp(self, toks, start=()):
        """Language model: log-probability of each of toks, then of the end, after `start`."""
        import torch
        y, st, out = [self.eos] + list(start), None, []
        with torch.no_grad():
            for i in range(1, len(y)): _, st = self.lm.score(torch.tensor(y[:i]), st, None)
            for t in list(toks) + [self.eos]:
                q, st = self.lm.score(torch.tensor(y), st, None); out.append(float(torch.log_softmax(q, -1)[t])); y.append(t)
        return out

    def read(self, crops):
        from hush import quality
        t = time.time(); nb = self.rec(crops, nbest=10); sec = time.time() - t
        if not nb: return dict(text='', T=len(crops), sec=sec, score=-99., eos=0., conf=-9., toks=[], nb=[])
        return dict(text=nb[0]['text'], toks=nb[0]['toks'], T=len(crops), sec=round(sec, 2), score=round(nb[0]['score'], 3), conf=round(float(quality.confidence(nb[0])), 3), eos=round(self.logp(nb[0]['toks'])[-1], 3),
                    nb=[(h['text'], h['toks'], round(h['score'], 3)) for h in nb])

    def second_after(self, a, b):
        """The second take's candidates scored again with the first text before them (the language model's share only)."""
        best = max(b['nb'], key=lambda h: h[2] + 0.3 * (sum(self.logp(h[1], a['toks'])) - sum(self.logp(h[1])))) if b['nb'] else ('',); return best[0]


def read(part, kind):
    f = f'{D}/{kind}_{part}.jsonl'; have = {json.loads(l)['id'] for l in open(f)} if os.path.exists(f) else set(); rd = None
    if kind == 'real': return real(part, f, have)
    from hush.segmenter import MouthActivity
    for sp in speakers(part):
        if sp in have: continue
        rd = rd or Reader(); s = S(sp, part, kind in ('broken', 'held'), kind == 'held'); tk = [g for g in L.handsfree_segments(s.s, MouthActivity(), tail_s=PAD) if not g['dropped']]; T, P = [], []
        for g in tk:
            t0, t1 = float(s.s.ts[g['i0']]), float(s.s.ts[g['i1']]); c = s.cut(t0, t1); T.append(dict(rd.read(c), t0=t0, t1=t1, start=float(g['t_start']), stop=float(g['t_stop'])))
        for i in range(len(tk) - 1):
            a, b = T[i], T[i + 1]
            if b['start'] - a['stop'] > WITHIN: continue
            c = np.concatenate([s.cut(a['t0'], a['t1']), s.cut(max(b['t0'], b['start'] - PAD), b['t1'])])
            if len(c) > 10 * 25: P.append(dict(i=i, skip=True)); continue
            P.append(dict(rd.read(c), i=i, after=rd.second_after(a, b)))
        out = dict(id=sp, refs=[x['ref'] for x in s.s.sents], sents=[[x['on'], x['off']] for x in s.s.sents], broken=s.broken, takes=T, pairs=P); open(f, 'a').write(json.dumps(out) + '\n')
        print(sp, len(tk), 'takes', len(P), 'pairs', flush=True)


def real(part, f, have):
    import re
    from eval import r6_activity_complete as C
    rd = None; norm = lambda w: re.sub(r"[^A-Z' ]", '', ' '.join(w).upper()).split()
    for k in A.keys('nasa', part):
        if k in have or not os.path.exists(f'{C.D}/{k}.words.json'): continue
        z = A.load('nasa', k); W = json.load(open(f'{C.D}/{k}.words.json')); R = z['runs']; crops = z['crops']; out = []
        for p in C.pauses(k):
            if not (0.7 <= p['gap'] <= 3.0) or p['other'] or not p['whole']: continue
            b0 = p['end'] + p['gap']; b1 = b0
            for a, b, w in R:            # the second take: until the next pause of 0.7 s, the reporter, or 6 s
                if b <= b0 + 0.01: continue
                if w != 1 or a - b1 > 0.7 or b - b0 > 6: break
                b1 = b
            if b1 - b0 < 0.4 or (b1 - b0) + (p['end'] - p['start']) > 9: continue
            y = z['y'][int(b0 * 25):int(b1 * 25)]
            if (y >= 0).mean() < 0.9: continue
            rd = rd or Reader(); cut = lambda a, b: np.asarray(crops[max(0, int(round(a * 25))):int(round(b * 25))])
            A_, B_ = rd.read(cut(p['start'] - PAD, p['end'] + PAD)), rd.read(cut(b0 - PAD, b1 + PAD)); J = rd.read(np.concatenate([cut(p['start'] - PAD, p['end'] + PAD), cut(b0 - PAD, b1 + PAD)]))
            said = lambda a, b: norm([w[0] for w in W if a - .15 <= (w[1] + w[2]) / 2 <= b + .15])
            out.append(dict(a=A_, b=B_, j=dict(J, after=rd.second_after(A_, B_)), ref=[said(p['start'], p['end']), said(b0, b1)], unfinished=p['unfinished'], gap=p['gap']))
        open(f, 'a').write(json.dumps(dict(id=k, pairs=out)) + '\n'); print(k[:40], len(out), flush=True)


# ---------------------------------------------------------------- deciding and counting
def load(part, kind):
    """-> speakers: [dict(refs, takes [text], pairs {i: dict(eos, gain, joint, after, sec, same: both takes hold one sentence)}, ...)]"""
    out = []; f = f'{D}/{kind}_{part}.jsonl'
    for l in open(f) if os.path.exists(f) else []:
        r = json.loads(l)
        if kind == 'real':
            for n, q in enumerate(r['pairs']):
                a, b, j = q['a'], q['b'], q['j']; out.append(dict(id=r['id'], refs=[' '.join(q['ref'][0] + q['ref'][1])], takes=[a['text'], b['text']], sec=a['sec'] + b['sec'],
                           pairs={0: dict(eos=a['eos'], gain=j['score'] - a['score'] - b['score'], joint=j['text'], after=j['after'], sec=j['sec'], secb=b['sec'], same=q['unfinished'])}))
            continue
        T, P = r['takes'], {}
        for q in r['pairs']:
            if q.get('skip'): continue
            a, b = T[q['i']], T[q['i'] + 1]; ov = lambda t, u: min(t['t1'], u[1]) - max(t['t0'], u[0]); same = any(ov(a, u) > .15 and ov(b, u) > .15 for u in r['sents'])
            P[q['i']] = dict(eos=a['eos'], gain=q['score'] - a['score'] - b['score'], joint=q['text'], after=q['after'], sec=q['sec'], secb=b['sec'], same=same)
        out.append(dict(id=r['id'], refs=r['refs'], takes=[t['text'] for t in T], pairs=P, sec=sum(t['sec'] for t in T), broken=sum(r['broken'])))
    return out


def starts(joint, a):
    j, a = joint.split(), a.split(); return j[:len(a)] == a


def apply(r, rule, how='replace'):
    """-> texts in order, and what happened. how: replace | append (typed text is never changed) | context (no joint reading used)"""
    out, i, n = [], 0, dict(joins=0, wrong=0, right=0, changed=0, sec=0.0, cand=len(r['pairs'])); T = r['takes']
    while i < len(T):
        p = r['pairs'].get(i)
        if p is not None and rule(p):
            n['joins'] += 1; n['wrong'] += not p['same']; n['right'] += p['same']; n['sec'] += p['sec']; ok = starts(p['joint'], T[i]); n['changed'] += not ok
            if how == 'replace' or (how == 'append' and ok): out.append(p['joint'])
            else: out += [T[i], p['after']]
            i += 2
        else: out.append(T[i]); i += 1
    return out, n


def errors(R, rule, how='replace'):
    e, w, N = [], [], {}
    for r in R:
        t, n = apply(r, rule, how); e.append(sum(L.sentence_errors(r['refs'], t))); w.append(sum(len(x.split()) for x in r['refs']))
        for k, v in n.items(): N[k] = N.get(k, 0) + v
    return np.array(e), np.array(w), N


NEVER, ALWAYS = (lambda p: False), (lambda p: True)
make = lambda e, g: (lambda p: p['eos'] < e and p['gain'] > g)


def ci(R, a, b, w):
    u = sorted({r['id'] for r in R}); G = np.array([u.index(r['id']) for r in R]); m = np.zeros((len(u), len(R))); m[G, np.arange(len(R))] = 1; A_, B_, W = m @ a, m @ b, m @ w
    i = np.random.default_rng(0).integers(0, len(u), (10000, len(u))); q = (B_[i].sum(1) - A_[i].sum(1)) / W[i].sum(1) * 100; return f'{(b.sum() - a.sum()) / w.sum() * 100:+.1f} [{np.percentile(q, 2.5):+.1f}, {np.percentile(q, 97.5):+.1f}]'


def report():
    V = {k: load('val', k) for k in ('paused', 'held')}; best = None; tried = 0
    for e in (-99, -1, -1.5, -2, -2.5, -3, -3.5, -4, -5, 99):
        for g in (-99, -6, -4, -2, 0, 2, 4, 6, 8):
            rule = make(e, g); tried += 1; tot = 0; j = 0
            for k, R in V.items():       # each kind counts the same, as a share of its words
                x, w, n = errors(R, rule); tot += x.sum() / w.sum(); j += n['joins']
            if best is None or (round(tot, 5), j) < best[:2]: best = (round(tot, 5), j, e, g)
    _, _, e, g = best; rule = make(e, g); log(f'\n== joining two takes; rule from validation ({tried} tried): joint text if log P(end after the first text) < {e} and joint score - both scores > {g}')
    for part in ('val', 'test', 'train'):
        for k in ('paused', 'held', 'broken', 'real'):
            R = load(part, k)
            if not R: continue
            a, w, _ = errors(R, NEVER); C = [p for r in R for p in r['pairs'].values()]
            log(f"   {part} {k}: {len({r['id'] for r in R})} speakers, {sum(len(r['refs']) for r in R)} sentences, {len(C)} pairs of takes within {WITHIN:.0f} s, {sum(p['same'] for p in C)} of them one sentence; two texts {100 * a.sum() / w.sum():.1f}% of words wrong")
            for name, ru, how in (('always joint', ALWAYS, 'replace'), ('joint only where it is one sentence', lambda p: p['same'], 'replace'), ('by rule', rule, 'replace'), ('by rule, typed text never changed', rule, 'append'), ('second take read after the first', ALWAYS, 'context')):
                b, _, n = errors(R, ru, how); log(f"      {name:36s} {100 * b.sum() / w.sum():5.1f}%  {ci(R, a, b, w):24s} joined {n['right']} of one sentence, {n['wrong']} of two; first text changed {n['changed']}; extra reading {n['sec'] / max(1, n['joins']):.1f} s a join" if how != 'context' else f"      {name:36s} {100 * b.sum() / w.sum():5.1f}%  {ci(R, a, b, w)}")


def through_app(kind, sps):
    """The app's own code (Hush._process, --join-pauses, Typist) on the test speakers' takes, with a text field it can read."""
    import threading, types
    from hush import app, cursor, joining
    from hush.segmenter import MouthActivity

    class Field:
        text = ''
        def type(self, t): self.text += t
        def press(self, k): self.text = self.text[:-1]
        def release(self, k): pass
    rd = Reader(); app.quality.read_spans = lambda lms: [(0, len(lms))]
    for sp in sps:
        s = S(sp, 'test', kind == 'held', True); out = {}
        for flag in (False, True):
            h = app.Hush.__new__(app.Hush); h.a = types.SimpleNamespace(min_confidence=-99, no_preview=True, learn=False, tta=False, keep_history=False, join_pauses=flag)
            h.lock = threading.Lock(); h.vocab_dirty = False; h.train = h.rescorer = h.ollama = h.pending = h.last = None; h.history = []; h.key_down = False; h.say = lambda *a: None; h.rec = rd.rec
            t = h.typist = app.Typist.__new__(app.Typist); t.copy_only = False; t.last_len = 0; t.kb = Field(); t.Key = types.SimpleNamespace(backspace=8); cursor.text_before_cursor = lambda *a: t.kb.text; w = 0.0; n = 0
            for g in L.handsfree_segments(s.s, MouthActivity(), tail_s=PAD):
                if g['dropped']: continue
                t0, t1 = float(s.s.ts[g['i0']]), float(s.s.ts[g['i1']]); c = s.cut(t0, t1); h._crops = lambda fr: (c, [None] * len(c)); u = time.time(); h._process([(t0, None), (t1, None)]); w += time.time() - u; n += 1
            assert t.kb.text == ''.join(x + ' ' for x in h.history)
            out['on' if flag else 'off'] = dict(texts=h.history, err=int(sum(L.sentence_errors([x['ref'] for x in s.s.sents], [x.upper().replace('.', '') for x in h.history]))), sec=w, takes=n)
        open(f'{D}/app_{kind}.jsonl', 'a').write(json.dumps(dict(id=sp, words=sum(len(x['ref'].split()) for x in s.s.sents), **out)) + '\n')


def app_report():
    for kind in ('held', 'paused'):
        R = [json.loads(l) for l in open(f'{D}/app_{kind}.jsonl')]; a, b, w = (np.array(x) for x in zip(*[(r['off']['err'], r['on']['err'], r['words']) for r in R]))
        n = sum(r['on']['takes'] for r in R); log(f"   through the app, test {kind}: {len(R)} speakers; option off {100 * a.sum() / w.sum():.1f}%, on {100 * b.sum() / w.sum():.1f}%  {ci(R, a, b, w)}; {n} takes, {sum(len(r['off']['texts']) - len(r['on']['texts']) for r in R)} joined; {sum(r['on']['sec'] - r['off']['sec'] for r in R) / n:.2f} s more a take on average")


def weight_report():
    """hush/joining.py's rule as it is, on validation speakers read with another language-model weight (LMDIR, LMW)."""
    from hush import joining
    rule = make(joining.UNFINISHED, joining.GAIN); log(f"\n== language-model weight {os.environ.get('LMW', '0.3')}, validation, rule unchanged ({joining.UNFINISHED}, {joining.GAIN})")
    for k in ('paused', 'held'):
        R = load('val', k); a, w, _ = errors(R, NEVER)
        for name, ru in (('always joint', ALWAYS), ('joint only where it is one sentence', lambda p: p['same']), ('by rule', rule)):
            b, _, n = errors(R, ru); log(f"   {k}: {len(R)} speakers; two texts {100 * a.sum() / w.sum():.1f}%; {name} {100 * b.sum() / w.sum():.1f}%  {ci(R, a, b, w)}; joined {n['right']} of one sentence, {n['wrong']} of two; first text changed {n['changed']}")


if __name__ == '__main__':
    if sys.argv[1] == 'weight': weight_report(); sys.exit()
    if sys.argv[1] == 'app': through_app(sys.argv[2], A.SP15[int(sys.argv[3])::2]); sys.exit()
    if sys.argv[1] == 'app_report': app_report(); sys.exit()
    if sys.argv[1] == 'words': words()
    elif sys.argv[1] == 'read': read(sys.argv[2], sys.argv[3])
    else: report()
