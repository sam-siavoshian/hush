"""Shared pieces of the objective study (eval/r6_objective_*.py): does training for what is measured (whole words, two
models voting, a beam with a language model) get more out of the same few clips than today's next-piece loss?

Speakers live in {DATA}/{corpus}/{speaker}/: <clip>.npy (T,96,96 uint8 mouth crops, 25 fps) and split.json
{"pool": [clip...], "test": [clip...], "text": {clip: TEXT}}. The first n pool clips are the "recorded" ones.
fit() repeats hush.adapt.train step for step when only the default loss is on (checked by the parity command of
eval/r6_objective_run.py), and adds: word-error (MWER) and contrastive losses over n-best lists scored as the app's
beam scores them, training both models on their combined probabilities, running averages, and clip selection.
"""
import sys, os, json, time, resource, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import torch.nn.functional as F
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import target_mask
from hush import adapt as A
from hush.trainer import word_errors

DATA = os.environ.get('R6_DATA', '/home/user/data/r6obj')
OUT = os.environ.get('R6_OUT', '/home/user/data/r6obj/runs')
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_objective_results.log')


def log_result(**kw):
    kw['time'] = time.strftime('%m-%d %H:%M')
    with open(LOG, 'a') as f:
        f.write(json.dumps(kw) + '\n')


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def split(corpus, spk):
    return json.load(open(f'{DATA}/{corpus}/{spk}/split.json'))


def clips(corpus, spk, which, n=None):
    """[(name, crops, text)] of the pool or test clips, in the frozen order. corpus 'cohort': eval/cohort.py (branch
    r6/cohort), pool = its 20 recorded clips, then its other training clips."""
    if corpus == 'cohort':
        from eval import cohort
        want = [c['name'] for w in (('rec20', 'train') if which == 'pool' else ('test',)) for c in cohort.clips(spk, w)][:n]
        return [(k, np.load(cohort.crop_path(k)), cohort.text(k)) for k in want]
    s = split(corpus, spk)
    return [(k, np.load(f'{DATA}/{corpus}/{spk}/{k}.npy'), s['text'][k]) for k in s[which][:n]]


_REC = None
START = os.environ.get('R6_START', '')   # other starting weights: {'main': {name: tensor}, 'second': {...}} (eval/r6_opentrain_pack.py)


def start_weights(rec, path):
    """Put other starting weights into both models. Any problem stops the run: a start that was silently left out would be
    read as a result."""
    sd = torch.load(path, map_location='cpu', weights_only=True)
    for m, part in zip(rec.models(), (sd['main'], sd['second'])):
        p = dict(m.named_parameters()); bad = [k for k, v in part.items() if k not in p or p[k].shape != v.shape or not k.startswith('encoder.')]
        if bad or not part or not all(bool(torch.isfinite(v).all()) for v in part.values()):
            raise ValueError(f'{path}: cannot be used as a start, e.g. {bad[:3]}')
        if all(torch.equal(p[k].detach().half(), v.half()) for k, v in part.items()):
            raise ValueError(f'{path}: these are the original weights')
        put(m, part)


def start_hash():
    import hashlib
    return hashlib.sha256(open(START, 'rb').read()).hexdigest() if START else None


def recognizer(beam=int(os.environ.get('R6_BEAM', 10)), lm=float(os.environ.get('R6_LM', 0.3))):
    """Both models and the app's joint beam search (full precision, so that the decoder passes gradients)."""
    global _REC
    if _REC is None:
        from hush.recognizer import Recognizer
        from selfadapt_lib import _mmap_load
        _mmap_load()  # frozen weights stay file-backed and shared between processes
        from hush.ensemble import SECOND_MODEL
        _REC = Recognizer(beam=beam, lm_weight=lm, second_model=SECOND_MODEL)
        assert _REC.voting
        if START:
            start_weights(_REC, START)
        for m in _REC.models():
            for p in m.parameters():
                p.requires_grad = False
    return _REC


_FAST = None


def fast_reader(rec):
    """The app's reader: same encoders and CTC layers as rec (so it follows training), 8-bit decoders and language model."""
    global _FAST
    if _FAST is None:
        from hush.recognizer import Recognizer
        from hush.ensemble import SECOND_MODEL
        _FAST = Recognizer(beam=rec.cfg['beam'], lm_weight=rec.cfg['lm_weight'], second_model=SECOND_MODEL, quantize=True)
        for a, b in zip(_FAST.models(), rec.models()):
            a.encoder, a.ctc = b.encoder, b.ctc
        _FAST.set_vocabulary([])  # the beam search must hold the shared CTC layers
    return _FAST


# ------------------------------------------------------------------ losses
def encode(model, x):
    return model.encoder(x.unsqueeze(0), None)[0]


def att_logits(model, enc, ys_in):
    return model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc.expand(len(ys_in), -1, -1), None)[0]


def ctc_logp(model, enc):
    return F.log_softmax(model.ctc.ctc_lo(enc), dim=-1)


def ctc_nll(logp, ys):
    """-log P(ys | x) by CTC for one or several token lists over the same clip."""
    n, T = len(ys), logp.shape[1]
    tgt = torch.tensor([t for y in ys for t in y], dtype=torch.long)
    return F.ctc_loss(logp.transpose(0, 1).expand(-1, n, -1), tgt, torch.full((n,), T), torch.tensor([len(y) for y in ys]),
                      blank=0, reduction='none', zero_infinity=True)


def hyp_scores(model, enc, logp, hyps):
    """0.9 attention + 0.1 CTC log-probability of each token list, with gradient (what one model adds to the beam)."""
    ys_in, ys_out = add_sos_eos(torch.nn.utils.rnn.pad_sequence([torch.tensor(h, dtype=torch.long) for h in hyps], batch_first=True, padding_value=-1), model.sos, model.eos, model.ignore_id)
    lp = F.log_softmax(att_logits(model, enc, ys_in), dim=-1)
    att = lp.gather(2, ys_out.clamp(min=0).unsqueeze(2)).squeeze(2).masked_fill(ys_out == model.ignore_id, 0).sum(1)
    return 0.9 * att - 0.1 * ctc_nll(logp, hyps)


def piece_loss(model, enc, logp, ys, ctc_weight, logits=None):
    """Today's loss (hush.adapt.loss_fn)."""
    y = torch.tensor(ys, dtype=torch.long).unsqueeze(0)
    ys_in, ys_out = add_sos_eos(y, model.sos, model.eos, model.ignore_id)
    pred = att_logits(model, enc, ys_in) if logits is None else logits
    l_ctc = F.ctc_loss(logp.transpose(0, 1), y, torch.tensor([enc.shape[1]]), torch.tensor([len(ys)]), blank=0, zero_infinity=True)
    return ctc_weight * l_ctc + (1 - ctc_weight) * model.criterion(pred, ys_out)


# ------------------------------------------------------------------ n-best lists
@torch.no_grad()
def nbest(rec, crops, ref, tok, n=8):
    """n-best of the joint beam for a training clip plus the true text: token lists, word errors, and each scorer's
    weighted share: 'lm', and per model (0: main, 1: second) its half of attention and CTC."""
    ys = tok(ref); ref = A.normalize_text(ref)
    out, seen, full = [], set(), rec
    rec = fast_reader(full)
    for h in rec.beam_search(_enter(rec, crops)):
        t = [int(i) for i in h.yseq.tolist()[1:-1]]
        text = A.normalize_text(rec.tokens_to_text(h.yseq.tolist()))
        if tuple(t) in seen or not t:
            continue
        seen.add(tuple(t))
        w, s = rec.beam_search.weights, {k: float(v) for k, v in h.scores.items()}
        out.append(dict(ys=t, err=word_errors(ref, text), lm=w['lm'] * s['lm'],
                        own=[w['decoder'] * s['decoder'] + w['ctc'] * s['ctc'], w['decoder2'] * s['decoder2'] + w['ctc2'] * s['ctc2']]))
        if len(out) >= n:
            break
    if not any(o['err'] == 0 for o in out):  # the true text must be in the list: score it as the beam would
        own = []
        x = A.to_input(crops)
        for m in full.models():
            e = encode(m, x); own.append(0.5 * float(hyp_scores(m, e, ctc_logp(m, e), [ys])[0]))
        lm = rec.beam_search.scorers['lm']
        st, tot, seq = None, 0.0, [rec.model.sos] + ys + [rec.model.eos]
        for i in range(1, len(seq)):
            s, st = lm.batch_score(torch.tensor([seq[:i]]), [st if st is None else st[0]], None)
            tot += float(s[0, seq[i]])
        out.append(dict(ys=ys, err=0, lm=rec.beam_search.weights['lm'] * tot, own=own))
    return out


def _enter(rec, crops):
    enc = rec.encode(crops)
    rec._set_second(enc[1])
    return enc[0]


def list_loss(scores, errs, kind, margin=1.0):
    """scores: the beam's score of each hypothesis. mwer: expected number of word errors (today's loss is a
    sum over the pieces of the sentence, so this is on its scale). contrast: how much
    probability the wrong ones hold against the true text, with a head start of `margin` per wrong word."""
    e = torch.tensor(errs, dtype=torch.float32)
    if kind == 'mwer':
        return (torch.softmax(scores, 0) * e).sum()
    s = scores + margin * e
    good = e == 0
    return torch.logsumexp(s, 0) - torch.logsumexp(s[good], 0)


# ------------------------------------------------------------------ training
def state(model, names):
    p = dict(model.named_parameters())
    return {n: p[n].detach().clone() for n in names}


@torch.no_grad()
def put(model, sd):
    p = dict(model.named_parameters())
    for n, v in sd.items():
        p[n].copy_(v)


def pick_names(model, mode):
    """The parameter groups of hush.adapt plus the ones used for the ablation."""
    if mode in ('frontend', 'frontend+norms', 'frontend+low', 'all'):
        return A.trainable_names(model, mode)
    fn = A.trainable_names(model, 'frontend+norms')
    return {'norms': [n for n in fn if not n.startswith('encoder.frontend.')],
            'conv3d': [n for n in fn if n.startswith('encoder.frontend.frontend3D')],
            'trunk': [n for n in fn if n.startswith('encoder.frontend.trunk')]}[mode]


def fit(rec, data, which=(0, 1), epochs=5, lr=1e-4, mode='frontend+norms', ctc_weight=0.1, seed=0, team=0.0,
        mwer=0.0, contrast=0.0, list_from=0, refresh=0, nb=8, vote=True, ema=0.0, on_pass=None, log=None, augment=True):
    """Train rec's models in place on data [(crops, text)].
    which: models to train. team: share of the loss taken from the combined (voting) probabilities, both models at once.
    mwer / contrast: weight of the list loss from pass `list_from` on; lists are made then and again every `refresh`
    passes (0: once). vote: score lists as the voting beam does (own half + the other model's and the language model's
    fixed share), else own score + language model. ema: decay of a running average of the weights.
    Returns {'states': [per model], 'ema': [per model] or None, 'loss': per-pass training loss, ...}."""
    tok = A.Tokenizer(rec.token_list)
    items = [(c, tok(t), t) for c, t in data]
    items = [d for d in items if 0 < len(d[1]) < len(d[0])]
    models = rec.models()
    res = dict(states=[None, None], ema=[None, None], loss=[], decode_s=0.0)
    groups = [tuple(which)] if team > 0 else [(i,) for i in which]
    first = None
    start = [state(m, pick_names(m, mode)) for m in models]
    for g in groups:
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        for i in range(2):  # each group starts from the original partner, as if trained in parallel
            if len(groups) > 1:
                put(models[i], start[i])
        names = {i: pick_names(models[i], mode) for i in g}
        par = []
        for i in g:
            p = dict(models[i].named_parameters())
            for n in names[i]:
                p[n].requires_grad = True; par.append(p[n])
        opt = torch.optim.AdamW(par, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(2, epochs * len(items)), pct_start=0.15)
        avg = [p.detach().clone() for p in par] if ema else None
        lists, hist = None, []
        for ep in range(epochs):
            if (mwer or contrast) and ep >= list_from and (lists is None or (refresh and (ep - list_from) % refresh == 0)):
                t = time.time()
                for m in models: m.eval()
                if ep == list_from and list_from == 0 and first is not None:  # both models start from the same lists
                    lists = first
                else:
                    lists = [nbest(rec, c, txt, tok, nb) for c, _, txt in items]
                    if ep == 0: first = lists
                res['decode_s'] += time.time() - t
            for i in g:
                models[i].train(); A._freeze_bn(models[i])
            order = list(range(len(items))); rng.shuffle(order); tot = tl = 0.0
            for j in order:
                crops, ys, txt = items[j]
                x = A.time_mask(A.to_input(A.augment(crops, rng, False), rng), rng) if augment else A.to_input(crops)
                encs = {i: encode(models[i], x) for i in g}
                logps = {i: ctc_logp(models[i], encs[i]) for i in g}
                y_in, y_out = add_sos_eos(torch.tensor([ys], dtype=torch.long), models[0].sos, models[0].eos, models[0].ignore_id)
                logits = {i: att_logits(models[i], encs[i], y_in) for i in g}
                own = sum(piece_loss(models[i], encs[i], logps[i], ys, ctc_weight, logits[i]) for i in g)
                loss = own
                if team > 0:
                    mix = 0.5 * sum(F.log_softmax(logits[i], -1) for i in g)
                    joint = (1 - ctc_weight) * models[0].criterion(mix, y_out) + ctc_weight * 0.5 * sum(ctc_nll(logps[i], [ys])[0] / len(ys) for i in g)
                    loss = team * len(g) * joint + (1 - team) * own
                if lists is not None:
                    L = lists[j]; hy = [h['ys'] for h in L]; errs = [h['err'] for h in L]
                    for i in (g if any(errs) and len(L) > 1 else ()):
                        s = hyp_scores(models[i], encs[i], logps[i], hy)
                        lm = torch.tensor([h['lm'] for h in L])
                        s = 0.5 * s + lm + torch.tensor([h['own'][1 - i] for h in L]) if vote else s + lm
                        extra = (mwer * list_loss(s, errs, 'mwer') if mwer else 0) + (contrast * list_loss(s, errs, 'contrast') if contrast else 0)
                        loss = loss + extra; tl += float(extra.detach())
                if not torch.isfinite(loss):
                    raise RuntimeError('training diverged')
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(par, 5.0); opt.step(); sched.step()
                tot += float(own.detach())
                if ema:
                    d = min(ema, (1 + opt.state[par[0]]['step'].item()) / (10 + opt.state[par[0]]['step'].item()))
                    torch._foreach_lerp_(avg, [p.detach() for p in par], 1 - d)
            for i in g: models[i].eval()
            hist.append((round(tot / len(items) / len(g), 4), round(tl / len(items) / len(g), 4)))
            if log: log(f'  models {g} pass {ep + 1}/{epochs}: loss {hist[-1][0]:.3f}, list loss {hist[-1][1]:.3f}')
            if on_pass: on_pass(g, ep + 1)
        res['loss'].append(hist)
        k = 0
        for i in g:
            res['states'][i] = state(models[i], names[i])
            if ema:
                res['ema'][i] = {n: avg[k + a] for a, n in enumerate(names[i])}; k += len(names[i])
        for p in par: p.requires_grad = False
    for i in which: put(models[i], res['states'][i])
    return res


# ------------------------------------------------------------------ measuring
@torch.no_grad()
def held_loss(model, test, tok):
    """Teacher-forced loss per clip: (attention, CTC per piece)."""
    out = []
    for _, c, t in test:
        ys = tok(t); e = encode(model, A.to_input(c)); lp = ctc_logp(model, e)
        y_in, y_out = add_sos_eos(torch.tensor([ys], dtype=torch.long), model.sos, model.eos, model.ignore_id)
        a = F.cross_entropy(att_logits(model, e, y_in)[0], y_out[0])
        out.append((round(float(a), 4), round(float(ctc_nll(lp, [ys])[0]) / len(ys), 4)))
    return out


def decode_test(rec, test, n=1):
    """[(errors, words, hypothesis)] with both models voting, as in the app."""
    out = []; rec = fast_reader(rec)
    for _, c, t in test:
        h = rec(c, nbest=n); h = A.normalize_text(h[0]['text']) if h else ''
        r = A.normalize_text(t); out.append((word_errors(r, h), len(r.split()), h))
    return out


def boot(rows, draws=5000, seed=0, over_speakers=True):
    """rows: {speaker: [(err_a, err_b, words)]} of the same clips in the same order -> (WER a, WER b, change, low, high) with
    clips drawn within speakers, and speakers drawn too if over_speakers."""
    rng = np.random.default_rng(seed); S = [np.array(v, float) for v in rows.values()]
    f = lambda parts: (lambda s: 100 * (s[1] - s[0]) / s[2])(sum(p.sum(0) for p in parts))
    d = []
    for _ in range(draws):
        ch = rng.integers(0, len(S), len(S)) if over_speakers and len(S) > 1 else range(len(S))
        d.append(f([S[c][rng.integers(0, len(S[c]), len(S[c]))] for c in ch]))
    t = sum(p.sum(0) for p in S)
    return 100 * t[0] / t[2], 100 * t[1] / t[2], f(S), *np.percentile(d, [2.5, 97.5])
