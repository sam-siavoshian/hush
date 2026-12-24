"""Per-user adaptation: fine-tune the visual front-end (and optionally lower encoder blocks) on the user's own
silent mouthing, recorded with known text in calibration mode or picked as a correction in the app.

Usage: python -m hush.adapt [--data ~/.hush/calib] [--out ~/.hush/adapter.pt]
Data: <id>.npy (T,96,96 uint8 mouth crops at 25 fps) + <id>.txt (the text that was mouthed).

Recipe (each part was measured, see README):
  * augmentation that mimics how the same person varies: speaking rate, head pose/scale, lighting, mirror;
  * a held-out check picks how long to train, then it retrains on everything for that long;
  * an L2 pull toward the original weights, so it specializes without forgetting.
"""
import os, re, glob, json, hashlib, argparse, random, time, copy
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import sentencepiece as spm
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import target_mask
from hush.recognizer import LET_FLARE_LEARN, ROOT, Recognizer, _swap_in
from hush.webcam_base import save_personal, shipped

SPM = os.path.join(ROOT, 'models', 'spm', 'unigram5000.model')
MIN_FRAMES = 10


def normalize_text(text):
    """Match the training transcripts: upper case, words and apostrophes only (typed corrections have punctuation)."""
    t = text.upper().replace('\u2019', "'")
    t = re.sub(r"[^A-Z0-9' ]+", ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


class Tokenizer:
    def __init__(self, token_list):
        self.sp = spm.SentencePieceProcessor(model_file=SPM)
        self.idx = {t: i for i, t in enumerate(token_list)}

    def __call__(self, text):
        pieces = self.sp.encode(normalize_text(text), out_type=str)
        return [self.idx.get(p, self.idx['<unk>']) for p in pieces]


# ---------------------------------------------------------------- augmentation
def augment(crops, rng, strong=True):
    """crops: (T,96,96) uint8 -> float32 (T,96,96). Same random transform for every frame of a clip."""
    x = crops.astype(np.float32)
    if strong:
        # speaking-rate change: resample the time axis by 0.85-1.15x
        r = rng.uniform(0.85, 1.15)
        n = max(MIN_FRAMES, int(round(len(x) / r)))
        idx = np.clip(np.round(np.linspace(0, len(x) - 1, n)).astype(int), 0, len(x) - 1)
        x = x[idx]
        # head pose / distance: small rotation, scale and shift
        ang, sc = rng.uniform(-6, 6), rng.uniform(0.93, 1.07)
        M = cv2.getRotationMatrix2D((48, 48), ang, sc)
        M[:, 2] += rng.uniform(-3, 3, 2)
        x = np.stack([cv2.warpAffine(f, M, (96, 96), borderMode=cv2.BORDER_REPLICATE) for f in x])
        # lighting: gain, offset, gamma
        g = rng.uniform(0.8, 1.25)
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** g
    x = x * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    return np.ascontiguousarray(np.clip(x, 0, 255))


def to_input(x, rng=None):
    """(T,96,96) -> (1,T,88,88) normalized; random 88 crop when rng is given, centre crop otherwise."""
    t = torch.as_tensor(np.ascontiguousarray(x)).float() / 255.0
    dy, dx = (rng.integers(0, 9, 2) if rng is not None else (4, 4))
    t = t[:, dy:dy + 88, dx:dx + 88]
    return ((t - 0.421) / 0.165).unsqueeze(0)


def time_mask(feats, rng, n_masks=2, max_frac=0.08):
    T = feats.shape[1]; feats = feats.clone()
    for _ in range(n_masks):
        n = int(rng.integers(0, max(1, int(T * max_frac)) + 1))
        if n:
            s = int(rng.integers(0, T - n + 1)); feats[:, s:s + n] = 0
    return feats


# ---------------------------------------------------------------- model parts
def trainable_names(model, mode):
    names = []
    for n, _ in model.named_parameters():
        take = n.startswith('encoder.frontend.')
        if mode in ('frontend+norms', 'frontend+low'):
            take |= n.startswith('encoder.embed.') or (n.startswith('encoder.') and 'norm' in n)
        if mode == 'frontend+low':
            take |= any(n.startswith(f'encoder.encoders.{i}.') for i in range(3))
        if mode == 'all':
            take = True
        if take:
            names.append(n)
    return names


def loss_fn(model, x, ys, ctc_weight=0.1):
    dev = next(model.parameters()).device
    enc, _ = model.encoder(x.unsqueeze(0).to(dev), None)
    y = torch.tensor(ys, dtype=torch.long, device=dev)
    logp = F.log_softmax(model.ctc.ctc_lo(enc), dim=-1).transpose(0, 1)
    if dev.type == 'mps':  # CTC loss is not implemented on MPS
        logp, yc = logp.float().cpu(), y.cpu()
    else:
        yc = y
    l_ctc = F.ctc_loss(logp, yc.unsqueeze(0), torch.tensor([enc.shape[1]]), torch.tensor([len(ys)]), blank=0, zero_infinity=True)
    ys_in, ys_out = add_sos_eos(y.unsqueeze(0), model.sos, model.eos, model.ignore_id)
    pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc, None)
    l_att = model.criterion(pred, ys_out)
    return ctc_weight * l_ctc.to(l_att.device) + (1 - ctc_weight) * l_att


def _freeze_bn(model):
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            m.eval()


@torch.no_grad()
def eval_loss(model, data):
    model.eval()
    return float(np.mean([float(loss_fn(model, to_input(c), ys)) for c, ys in data])) if data else float('nan')


def train(model, data, epochs, lr, names, l2sp, strong, rng, log, val=None):
    """Returns per-epoch validation losses (if val is given)."""
    params = dict(model.named_parameters())
    for n, p in params.items():
        p.requires_grad = n in names
    train_p = [params[n] for n in names]
    anchor = [p.detach().clone() for p in train_p]
    fused = all(p.device.type in ('cpu', 'cuda') for p in train_p)   # the same update in one pass over the weights
    opt = torch.optim.AdamW(train_p, lr=lr, weight_decay=0.0, fused=fused)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(2, epochs * len(data)), pct_start=0.15)
    hist, t0 = [], time.time()
    for ep in range(epochs):
        model.train(); _freeze_bn(model)
        order = list(range(len(data))); rng.shuffle(order); tot = 0.0
        for i in order:
            crops, ys = data[i]
            x = time_mask(to_input(augment(crops, rng, strong), rng), rng)
            loss = loss_fn(model, x, ys)
            if l2sp > 0:
                loss = loss + l2sp * sum(((p - a) ** 2).sum() for p, a in zip(train_p, anchor))
            if not torch.isfinite(loss):
                raise RuntimeError('training diverged (loss is not a number)')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_p, 5.0); opt.step(); sched.step()
            tot += float(loss.detach())
        v = eval_loss(model, val) if val else float('nan')
        hist.append(v)
        log(f'  epoch {ep + 1}/{epochs}  train loss {tot / len(data):.3f}' + (f'  held-out loss {v:.3f}' if val else '') + f'  ({time.time() - t0:.0f}s'
            + (f', about {(time.time() - t0) / (ep + 1) * (epochs - ep - 1) / 60:.0f} min left)' if ep + 1 < epochs else ')'))
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return hist


def load_pairs(data_dir, with_names=False):
    """Calibration clips + corrections saved by the app: (crops, text) or (name, crops, text). Skips broken files."""
    pairs = []
    for f in sorted(glob.glob(os.path.join(data_dir, '*.npy'))):
        t = f[:-4] + '.txt'
        if not os.path.exists(t):
            continue
        text = open(t, encoding='utf-8').read().strip()
        try:
            c = np.load(f)
        except Exception:
            continue
        if text and c.ndim == 3 and c.shape[1:] == (96, 96) and len(c) >= MIN_FRAMES:
            pairs.append((os.path.basename(f)[:-4], c, text) if with_names else (c, text))
    return pairs


HELDOUT_RULE = 1  # bump if the held-out selection below changes


def is_heldout(name):
    """About 1 clip in 10 is never trained on and serves to check each new personal model. Fixed per clip, so a
    clip stays held out as more clips are added, and older models never saw it either."""
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 10 == 0


MIN_HELD = 6  # the check runs once this many clips are held out


def held_out(names):
    """The recorded clips to keep back for the check (1 in 10, is_heldout). Empty = too few clips to check anything."""
    held = {n for n in names if is_heldout(n)}
    return held if len(held) >= MIN_HELD else set()


def unseen_by_model(old):
    """From the last training report: the clips that were kept back from the personal model now in use ([] = it was
    trained on everything, so it can't be compared fairly), or None if only the 1 in 10 rule was used then."""
    if old.get('heldout_rule') != HELDOUT_RULE:
        return []
    if 'model_held' in old:
        return old['model_held']
    return None if old.get('installed') and old.get('heldout') else []


def word_error(rec, pairs):
    """Share of words wrong (substituted, missing or extra words / words said), over all clips."""
    from hush.quality import confidence
    from hush.trainer import word_errors
    refs = [normalize_text(t) for _, t in pairs]
    best = [(rec(c, nbest=1) or [{'text': ''}])[0] for c, _ in pairs]
    err, n = [word_errors(r, normalize_text(h['text'])) for r, h in zip(refs, best)], [max(1, len(r.split())) for r in refs]
    wer = sum(err) / max(1, sum(len(r.split()) for r in refs))
    if any('scores' in h for h in best):      # for doubt_line; kept under the result, as one recognizer may be checked in several states
        rec.__dict__.setdefault('doubts', {})[wer] = [(e / k, confidence(h) if 'scores' in h else -5.0) for e, k, h in zip(err, n, best)]
    return wer


def doubt_line(rec, wer):
    """Does Hush know when it is lost, on these clips? On people speaking aloud its "(low confidence)" note marked 85% of the badly read clips
    and 6% of the well read ones (docs/research/r7_lost.md); nobody has checked it on silent mouthing or with a personal model.
    -> (what to print, counts for the report) or (None, None)."""
    from hush.quality import MID_CONF
    rows = getattr(rec, 'doubts', {}).get(wer)
    if not rows: return None, None
    bad, good = [c < MID_CONF for w, c in rows if w >= .5], [c < MID_CONF for w, c in rows if w <= .1]
    counts = dict(bad=len(bad), bad_marked=sum(bad), good=len(good), good_marked=sum(good))
    return (f'  does Hush notice when it is lost? Of {len(bad)} set-aside clips with half the words wrong or more it doubted {sum(bad)}, '
            f'of {len(good)} read (almost) right {sum(good)}'), counts


AUTO_ONLY_MIN = 60  # clips kept from normal use that are enough to train with (almost) no recorded clips


def use_check(rec, pairs):
    """What can be checked without true text, on clips from normal use that were not trained on:
    (average confidence of the reading, share of the words Hush typed back then that the model still reads)."""
    from hush.quality import confidence
    from hush.trainer import word_errors
    confs, err, words = [], 0, 0
    for c, t in pairs:
        h = (rec(c, nbest=1) or [None])[0]
        ref = normalize_text(t)
        confs.append(confidence(h) if h else -5.0)
        err += word_errors(ref, normalize_text(h['text']) if h else ''); words += len(ref.split())
    return float(np.mean(confs)) if confs else float('nan'), 1.0 - err / max(1, words)


def use_check_ok(before, after, conf_drop=0.03, min_same=0.3):
    """Accept a model trained on Hush's own readings unless it looks broken. Measured on the MEAD proxy
    (eval/selfadapt_*.py): models that got better read 54-77% of the earlier guesses' words the same and were
    0.03-0.10 MORE confident; a broken model (batch-norm statistics re-estimated) kept 4-13% and was 0.10-0.19
    less confident. This catches a collapse, not a slightly worse model: nothing without true text can."""
    return after[0] >= before[0] - conf_drop and after[1] >= min_same


def adapt(rec, pairs, epochs=5, lr=1e-4, mode='frontend+norms', l2sp=0.0, strong=False, seed=0, max_epochs=10, log=print):
    """Fine-tune rec.model in place. epochs=None: pick the count on a held-out split, then retrain on all data.
    The defaults won a comparison on 3 speakers (eval/adapt_sweep.py): a higher learning rate, strong augmentation,
    an L2-SP anchor and held-out epoch picking were each worse on the speaker or on other faces.
    Returns the state dict of the trained parameters."""
    rng = np.random.default_rng(seed); random.seed(seed); torch.manual_seed(seed)
    tok = Tokenizer(rec.token_list)
    model = rec.model
    data = [(c, tok(t)) for c, t in pairs]
    data = [(c, ys) for c, ys in data if 0 < len(ys) < len(c)]  # CTC needs more frames than tokens
    names = trainable_names(model, mode)
    if not data:
        raise ValueError('no usable calibration clips')
    if epochs is None:
        if len(data) >= 12:
            base = copy.deepcopy({n: p.detach().clone() for n, p in model.named_parameters() if n in names})
            idx = list(range(len(data))); rng.shuffle(idx)
            n_val = max(3, len(data) // 6)
            val = [data[i] for i in idx[:n_val]]; tr = [data[i] for i in idx[n_val:]]
            log(f'choosing training length on {len(tr)} clips, checking on {n_val} held-out clips')
            hist = train(model, tr, max_epochs, lr, names, l2sp, strong, rng, log, val=val)
            epochs = int(np.nanargmin(hist)) + 1
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in base:
                        p.copy_(base[n])
            log(f'best held-out result after {epochs} epochs; retraining on all {len(data)} clips')
        else:
            epochs = 5
    train(model, data, epochs, lr, names, l2sp, strong, rng, log)
    return {n: p.detach().clone() for n, p in model.named_parameters() if n in set(names)}


class FlareUntrained(Exception):
    """FLARE could not be trained on this person. Then it must not vote beside the trained Hush models either.
    have: parts of the personal model that were trained before it failed."""
    def __init__(self, why, have=None):
        super().__init__(why); self.have = have


def adapt_models(rec, pairs, device='cpu', first=None, have=None, **fit):
    """Train the first model and, if loaded, the second one on the same clips (both vote in the app; training only
    the first made the pair worse, see Recognizer.load_adapter). Leaves the trained weights in place and returns
    the adapter to save: {'main': ..., 'second': ...}. rec.unload_adapter() still restores the originals.
    first: clips kept from normal use (labelled with what Hush read), trained on before the recorded `pairs`, which
    then get a run of their own. On 6 MEAD speakers (20 recorded + 130 use clips, both models, the app's decoding)
    this beat one run on both mixed: 40.6% vs 42.8% of words wrong (-2.2, 95% interval -4.1 to -0.5; 5 speakers
    better, none worse; docs/research/label_free_personalization.md).
    have: parts trained before on the same clips ({'main': ...}); they are loaded, not trained again."""
    rec.unload_adapter()
    out, main = {}, rec.model
    for i, (key, model, orig) in enumerate([('main', rec.model, rec._orig), ('second', rec.model2, rec._orig2)]):
        if model is None:
            continue
        if have and key in have:
            _swap_in(model, have[key], orig); rec.adapter_loaded = True; out[key] = have[key]
            continue
        if rec.model2 is not None:
            print(f'model {i + 1} of 2', flush=True)
        params = dict(model.named_parameters())
        for n in trainable_names(model, fit.get('mode', 'frontend+norms')):  # keep the originals restorable
            orig.setdefault(n, params[n].detach().cpu().clone())
        rec.adapter_loaded = True
        model.to(device); rec.model = model
        try:
            if first:
                adapt(rec, first, **dict(fit, epochs=fit.get('epochs') or 5))
            sd = adapt(rec, pairs, **fit)
        finally:
            rec.model = main; model.to('cpu')
        out[key] = {k: v.detach().cpu() for k, v in sd.items()}
    if getattr(rec, 'flare', None) is not None and have and 'flare' in have:
        rec.flare.personal(have['flare']); rec.let_flare_vote(True); out['flare'] = have['flare']
    elif getattr(rec, 'flare', None) is not None:
        print('FLARE', flush=True)
        try:
            out['flare'] = rec.flare.learn(pairs, first, fit.get('seed', 0))
        except Exception as e:       # run() starts again without it
            raise FlareUntrained(str(e) or type(e).__name__, have=out) from None
    rec._set_voting(rec.model2 is not None)
    rec._weights_changed()      # hush/beam.py keeps copies of decoder weights, which mode='all' trains
    return out


NOTHING_TRAINED = ('Nothing was trained, and your personal model is as it was. Run the same command again when that is solved, '
                   'or train without FLARE: python -m hush.train --fit')


def training_recognizer(a):
    """The models the app will use, untrained: both Hush models, one (--single-model), the main one and FLARE (--flare), or all three."""
    from hush.ensemble import SECOND_MODEL
    voter = None
    if getattr(a, 'three_models', False):      # all three. Stops here, before any training, if they cannot be loaded or trained
        from hush import three
        from hush.flare_vote import open_voter
        if not os.path.exists(SECOND_MODEL): raise SystemExit('--three-models needs the second model: ./setup_hush.sh downloads it. Nothing was trained.')
        try: three.check_room()
        except MemoryError as e: raise SystemExit(f'{e}. Close other programs, browsers and Hush itself first. {NOTHING_TRAINED}') from None
        voter = open_voter(a.flare)
        if voter is None: raise SystemExit(NOTHING_TRAINED)
        return Recognizer(device='cpu', beam=10, second_model=SECOND_MODEL, flare=voter, base_adapter=shipped())
    if getattr(a, 'flare', ''):
        from hush.flare_vote import open_voter
        voter = open_voter(a.flare)
        if voter is None and getattr(a, 'flare_or_stop', False): raise SystemExit(NOTHING_TRAINED)
    rec = Recognizer(device='cpu', beam=10, second_model=None if a.single_model or voter is not None else SECOND_MODEL, flare=voter, base_adapter=shipped())
    rec.flare, rec.flare_path = voter, getattr(a, 'flare', '')
    if voter is not None:
        try: voter.check_room()      # now, not after Hush's training
        except MemoryError as e:
            if getattr(a, 'flare_or_stop', False): raise SystemExit(f'FLARE: {e}. Close other programs, browsers first. {NOTHING_TRAINED}') from None
            raise FlareUntrained(str(e)) from None
    return rec


def train_models(a, rec, pairs, first, fit, have=None):
    """adapt_models on a.device, or on the CPU if that fails."""
    try:
        return adapt_models(rec, pairs=pairs, device=a.device, first=first, have=have, **fit)
    except RuntimeError as e:
        if a.device == 'cpu':
            raise
        print(f'{a.device} training failed ({e}); retrying on CPU', flush=True)
        rec.unload_adapter()
        return adapt_models(rec, pairs=pairs, device='cpu', first=first, have=have, **fit)


def without_flare(a, sd, held, pairs, first, fit):
    """(share of words wrong on held, adapter) of the personal model this person would get without --flare: both Hush models trained
    and voting (one with --single-model). The main model is taken from sd: it is the same."""
    print('For the comparison: Hush without FLARE, both of its models trained', flush=True)
    b = argparse.Namespace(**dict(vars(a), flare='')); rec = training_recognizer(b)
    parts = train_models(b, rec, pairs, first, fit, have={'main': sd['main']})
    return word_error(rec, held), parts


def leave_flare_out(a, why, report_path, **more):
    """Train (or, with have, only check and install) the personal model without FLARE, and write down why and what would change it."""
    print(f'FLARE stays out of your personal model, and Hush uses its own trained models: {why}', flush=True)
    _run(argparse.Namespace(**dict(vars(a), flare='', three_models=False, **more)))
    try:
        r = dict(json.load(open(report_path)), flare_out=why); tmp = report_path + '.tmp'
        json.dump(r, open(tmp, 'w'), indent=1); os.replace(tmp, report_path)
    except Exception as e:
        print('(could not note why FLARE stays out:', e, ')')


def default_device():
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def fit_from_use(a, named, auto_named, report_path):
    """Train with no (or under 10) recorded clips, on the sentences Hush typed in normal use, labelled with what it
    read. Measured on 6 MEAD speakers with 150 such clips each and no true text at all (both models voting, as in
    the app; docs/research/label_free_personalization.md): 48.1% -> 45.8% of words wrong on sentences never trained
    on (-2.3, 95% interval -4.3 to -0.5; no speaker worse). 20 recorded sentences gave 42.3% in a tenth of the time.
    There is no true text to check the result on, so it is only checked for a collapse (use_check_ok)."""
    held_names = {n for n, _, _ in auto_named if is_heldout(n)}
    if len(held_names) < 6:  # the collapse check needs a few unseen clips: always keep at least 6 back
        rest = sorted(n for n, _, _ in auto_named if n not in held_names)
        held_names |= set(rest[-(6 - len(held_names)):])
    held = [(c, t) for n, c, t in auto_named if n in held_names]
    recorded = [(c, t) for _, c, t in named]
    use = [(c, t) for n, c, t in auto_named if n not in held_names]
    train_pairs = recorded + use
    print(f'Fewer than 10 recorded clips: learning from {len(train_pairs)} sentences of normal use, labelled with what Hush '
          f'read. (Recording 20 sentences helps more, and the result is checked: python -m hush.train)', flush=True)
    rec = training_recognizer(a)
    report = dict(time=time.strftime('%Y-%m-%d %H:%M'), clips=len(named), trained_on=len(train_pairs), heldout=0,
                  heldout_rule=HELDOUT_RULE, models=len(rec.models()) + (rec.flare is not None), from_use=len(auto_named), mode='from_use')
    before = use_check(rec, held) if len(held) >= 4 else None
    t0 = time.time()
    fit = dict(epochs=a.epochs or 5, lr=a.lr, mode=a.mode, l2sp=a.l2sp, strong=a.strong_aug)
    stages = dict(pairs=recorded, first=use) if recorded else dict(pairs=use)  # use clips first, then the recorded ones
    try:
        if getattr(a, 'three_models', False):
            from hush import three
            rec = None; sd, rec, _ = three.train(a, stages['pairs'], stages.get('first'), fit)
        else:
            sd = adapt_models(rec, device=a.device, have=getattr(a, 'have', None), **stages, **fit)
    except RuntimeError as e:
        if a.device == 'cpu' or rec is None:
            raise
        print(f'{a.device} training failed ({e}); retrying on CPU', flush=True)
        rec.unload_adapter()
        sd = adapt_models(rec, device='cpu', **stages, **fit)
    report['minutes'] = round((time.time() - t0) / 60, 1)
    install = True
    if before is not None:
        after = use_check(rec, held)
        report['use_check'] = dict(clips=len(held), confidence_before=round(before[0], 3), confidence_after=round(after[0], 3),
                                   same_words_after=round(after[1], 3))
        install = a.force or use_check_ok(before, after)
        print(f'  sanity check on {len(held)} unseen sentences of normal use: confidence {before[0]:.2f} -> {after[0]:.2f}, '
              f'{after[1]:.0%} of the words read as before', flush=True)
    report['installed'] = install
    if install:
        tmp = a.out + '.tmp'
        save_personal(sd, tmp); os.replace(tmp, a.out)
        print('INSTALLED', a.out, '(from normal use; no before/after check is possible without recorded clips)', flush=True)
    else:
        print('NOT INSTALLED: the new model looks broken on unseen sentences, so nothing changes (--force installs it anyway).', flush=True)
    tmp = report_path + '.tmp'
    json.dump(report, open(tmp, 'w'), indent=1); os.replace(tmp, report_path)


def main(flare_or_stop=False):
    """flare_or_stop: with --flare, stop before training if FLARE cannot take part, instead of training for many minutes without it."""
    ap = argparse.ArgumentParser(description='Train Hush on your own lips: clips from training mode and your corrections.')
    ap.add_argument('--data', default=os.path.expanduser('~/.hush/calib'))
    ap.add_argument('--out', default=os.path.expanduser('~/.hush/adapter.pt'))
    ap.add_argument('--auto-data', default=os.path.expanduser('~/.hush/auto'),
                    help="clips Hush typed in normal use, labelled with what it read (see hush/autolearn.py); '' = none")
    ap.add_argument('--voice-data', default=os.path.expanduser('~/.hush/voice'),
                    help="clips of sentences said aloud, labelled by the local speech recognizer (hush/voice.py, opt-in); '' = none")
    ap.add_argument('--epochs', type=int, default=5, help='training passes over your clips; 0 = choose on held-out clips')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--l2sp', type=float, default=0.0, help='pull weights back toward the original model')
    ap.add_argument('--strong-aug', action='store_true', help='heavier augmentation (rotation, scale, speed); measured worse')
    ap.add_argument('--mode', default='frontend+norms', choices=['frontend', 'frontend+norms', 'frontend+low', 'all'])
    ap.add_argument('--device', default=default_device())
    ap.add_argument('--force', action='store_true', help='install the new model even if the check says it is not better')
    ap.add_argument('--single-model', action='store_true', help='train only the first model (the app then uses it alone)')
    ap.add_argument('--flare', nargs='?', const='auto', default='', metavar='FILE', help='experimental: train the main model and FLARE (see python -m hush.app --help)')
    ap.add_argument('--three-models', action='store_true', help='experimental: train both Hush models and FLARE. All three are kept unless the main model and FLARE, or both Hush models, read you clearly better')
    from hush.three import imply
    a = imply(ap, ap.parse_args()); a.flare_or_stop = flare_or_stop
    run(a)


def run(a):
    try:
        return _run(a)
    except FlareUntrained as e:
        from hush.three import TRAIN
        why, have = f'{e}. ' + (f'To try again: {TRAIN}' if getattr(a, 'three_models', False) else LET_FLARE_LEARN), e.have
    leave_flare_out(a, why, os.path.join(os.path.dirname(a.out), 'training_report.json'), have=have)


def _run(a):
    report_path = os.path.join(os.path.dirname(a.out), 'training_report.json')
    named = load_pairs(a.data, with_names=True)
    print(f'{len(named)} usable clips in {a.data}', flush=True)
    voice_named = []
    if a.voice_data and os.path.isdir(a.voice_data):  # sentences said aloud (opt-in): trained on first, see hush/voice.py
        from hush import voice
        voice_named = voice.training_clips(a.voice_data)
    try:
        old = json.load(open(report_path)) if os.path.exists(report_path) else {}
    except Exception:
        old = {}
    names = held_out([n for n, _, _ in named])
    if voice_named and (not names if len(named) >= 10 else len(voice_named) >= voice.VOICE_MIN):
        return voice.fit_with_voice(a, named, voice_named, report_path)  # no check on recorded clips yet: checked on voice clips
    if len(named) < 10:
        auto_named = load_pairs(a.auto_data, with_names=True) if a.auto_data and os.path.isdir(a.auto_data) else []
        if len(auto_named) < AUTO_ONLY_MIN:
            raise SystemExit(f'Need at least 10 recorded clips (30+ recommended; run: python -m hush.train), or '
                             f'{AUTO_ONLY_MIN} clips kept from normal use (you have {len(auto_named)}).')
        return fit_from_use(a, named, auto_named, report_path)
    held = [(c, t) for n, c, t in named if n in names]
    measure = bool(held)
    train_pairs = [(c, t) for n, c, t in named if n not in names]
    auto = load_pairs(a.auto_data) if a.auto_data and os.path.isdir(a.auto_data) else []
    if auto and measure:
        print(f'+ {len(auto)} clips from normal use (labelled with what Hush read), trained on first', flush=True)
    elif auto:
        print(f'({len(auto)} clips from normal use are waiting: they are used once the before/after check runs, '
              f'at about 60-80 recorded clips)', flush=True)
        auto = []
    if voice_named:  # (here the before/after check on recorded clips runs)
        print(f'+ {len(voice_named)} voice clips (text heard by the speech recognizer), trained on first', flush=True)
        auto = [(c, t) for _, c, t in voice_named] + auto
    from hush.ensemble import SECOND_MODEL
    rec = training_recognizer(a)
    report = dict(time=time.strftime('%Y-%m-%d %H:%M'), clips=len(named), trained_on=len(train_pairs) + len(auto),
                  heldout=len(held) if measure else 0, heldout_rule=HELDOUT_RULE, models=len(rec.models()) + (rec.flare is not None),
                  from_use=len(auto) - len(voice_named), from_voice=len(voice_named))
    cur_wer, unseen = None, unseen_by_model(old)
    if measure:
        print(f'checking on {len(held)} held-out clips (never trained on) ...', flush=True)
        report['original_wer'] = word_error(rec, held)
        try:
            if getattr(a, 'cur_wer', None) is not None:      # measured a moment ago, as the app reads today
                cur_wer = report['current_wer'] = a.cur_wer
            elif os.path.exists(a.out) and unseen != [] and all(is_heldout(n) or n in (unseen or ()) for n in names):
                from hush.app import knows_flare
                if rec.flare is not None and not getattr(a, 'three_models', False) and not knows_flare(a.out):  # today's model has no part for FLARE: the app reads without it
                    now = Recognizer(device='cpu', beam=10, second_model=SECOND_MODEL, base_adapter=shipped())
                    if now.load_adapter(a.out): cur_wer = report['current_wer'] = word_error(now, held)
                    del now
                elif rec.load_adapter(a.out):  # measured the way the app would use it
                    cur_wer = report['current_wer'] = word_error(rec, held)
                rec.unload_adapter()
        except Exception as e:
            print('(could not check the current personal model:', e, ')')
        print(f'  original model: {report["original_wer"]:.1%} of words wrong'
              + (f', your current model: {cur_wer:.1%}' if cur_wer is not None else ''), flush=True)
    print(f'training on {len(train_pairs)} clips' + (f' (after {len(auto)} voice and normal-use clips)' if auto else '') + f', {a.device}', flush=True)
    t0 = time.time()
    fit = dict(epochs=a.epochs or None, lr=a.lr, mode=a.mode, l2sp=a.l2sp, strong=a.strong_aug)
    all_three = getattr(a, 'three_models', False)
    if all_three:
        from hush import three
        rec = None      # its memory is needed
        sd, rec, res = three.train(a, train_pairs, auto, fit, (lambda r: word_error(r, held)) if measure else None)
    else:
        sd = train_models(a, rec, train_pairs, auto, fit, have=getattr(a, 'have', None))
    report['minutes'] = round((time.time() - t0) / 60, 1)
    install = True
    if measure:
        if all_three:
            name, sd, why = three.keep(sd, res); report.update(new_wer=res[name], compared=res)
            if name == 'both': rec = None; return leave_flare_out(a, why, report_path, have=sd, cur_wer=cur_wer)
            if name == 'pair': report.update(models=2, second_out=why); print(f'The second model stays out of your personal model: {why}', flush=True)
        else:
            report['new_wer'] = word_error(rec, held)
        if not all_three and rec.flare is not None:  # does the vote help this person? An untypical mouth may be beyond FLARE even after training
            rec = None      # its memory is needed for the other one
            alone, parts = without_flare(a, sd, held, train_pairs, auto, fit); report['new_wer_without_flare'] = alone
            print(f'  with FLARE {report["new_wer"]:.1%} of words wrong, without it {alone:.1%} (both Hush models trained)', flush=True)
            if report['new_wer'] > alone:
                why = f'on your set-aside clips Hush without it reads you better ({alone:.1%} of words wrong against {report["new_wer"]:.1%}). Training again with more clips may change that'
                return leave_flare_out(a, why, report_path, have=parts, cur_wer=cur_wer)
        best_before = min(report['original_wer'], cur_wer if cur_wer is not None else 1e9)
        install = a.force or report['new_wer'] <= best_before + 0.005
        print(f'  new model: {report["new_wer"]:.1%} of words wrong (original {report["original_wer"]:.1%})', flush=True)
        line, counts = doubt_line(rec, report['new_wer'])
        if line: report['doubt'] = counts; print(line, flush=True)
    report['installed'] = install
    if install or unseen is not None:  # which clips the model now in use has not seen, also after a rejected run
        report['model_held'] = sorted(names) if install else unseen
    else:
        report['model_held'] = sorted(n for n in names if is_heldout(n))
    if install:
        tmp = a.out + '.tmp'
        save_personal(sd, tmp); os.replace(tmp, a.out)  # never leave a half-written adapter behind
        print('INSTALLED', a.out, f'({sum(v.numel() for part in sd.values() for v in part.values()) / 1e6:.1f}M params)', flush=True)
    else:
        print('NOT INSTALLED: the new model was not better on your held-out clips, so the previous one stays. '
              'Record more clips (or use --force).', flush=True)
        if unseen == [] and os.path.exists(a.out):
            print(f'(That previous personal model was never checked. To go back to the original model, delete {a.out})', flush=True)
    if measure:
        print('(The check covers only the days and the light you recorded in. Clips from other days make it stronger.)', flush=True)
    else:
        if rec.flare is not None: print('FLARE votes, and nobody has checked whether that helps or hurts with your face.', flush=True)
        print(f'NOT CHECKED: nobody knows yet whether this model reads you better or worse. The check needs '
              f'{MIN_HELD} clips set aside (about 1 in 10, so 60-80 recorded clips); you have {len(named)}.', flush=True)
    tmp = report_path + '.tmp'
    json.dump(report, open(tmp, 'w'), indent=1); os.replace(tmp, report_path)


if __name__ == '__main__':
    main()
