"""Two looks at the same sentence, decoded together (docs/research/r6_retake.md).

Two takes of the same words have different timing, so their video frames cannot be averaged. The attention decoder
does not care about time: at every step of the beam search each take gives log-probabilities for the next word piece
(from its own encoder output, with its own CTC prefix score), and they are added, as hush/ensemble.py does for two
models. The language model, the user's vocabulary and the personal language model count once.
"""
import torch

from hush.ensemble import OwnInputCTC, OwnInputDecoder

LIP = ('decoder', 'ctc', 'decoder2', 'ctc2')  # the scorers of hush/ensemble.py that look at the video
MAX_TAKES = 3  # the last ones; each adds about 1 s of reading
SAME = -1.81   # alike() above this: a repeat. 1 false alarm in 2,698 pairs of different sentences; finds 71-97%
SCALE = 1.0  # total weight of the lips against the language model, 1.0 = the same as for one take


def _models(rec):
    return [rec.model] + ([rec.model2] if rec.voting else [])


def build(rec, n_takes):
    """A beam search over n_takes takes. It shares every scorer that does not look at the video with rec's own."""
    from espnet.nets.batch_beam_search import BatchBeamSearch
    base = rec.beam_search
    scorers = {k: s for k, s in base.scorers.items() if k not in LIP and k in base.weights}
    weights = {k: base.weights[k] for k in scorers}
    inputs = []  # (take, model, decoder scorer, ctc scorer)
    for t in range(n_takes):
        for m, model in enumerate(_models(rec)):
            dec, ctc = OwnInputDecoder(model.decoder), OwnInputCTC(model.ctc, model.eos)
            scorers[f'decoder_{t}_{m}'], scorers[f'ctc_{t}_{m}'] = dec, ctc
            weights[f'decoder_{t}_{m}'] = weights[f'ctc_{t}_{m}'] = 1.0  # set for each sentence
            inputs.append((t, m, dec, ctc))
    bs = BatchBeamSearch(beam_size=base.beam_size, vocab_size=base.n_vocab, weights=weights, scorers=scorers, sos=base.sos,
                         eos=base.eos, token_list=base.token_list, pre_beam_score_key='full').eval()
    return bs, inputs


@torch.no_grad()
def decode(rec, encs, nbest=10, take_weights=None, scale=SCALE, search=None):
    """encs: one Recognizer.encode() result per take. Returns the n-best list of Recognizer.decode(): 'decoder' and
    'decoder2' are the takes' weighted means, so quality.confidence() reads it as usual; 'takes' holds the summed
    decoder log-probability of each take on its own."""
    encs = [e if isinstance(e, tuple) else (e,) for e in encs]
    n = len(encs)
    w = [1.0 / n] * n if take_weights is None else [x / sum(take_weights) for x in take_weights]
    bs, inputs = search or build(rec, n)
    c = rec.cfg
    share = [1 - rec.second_weight, rec.second_weight] if rec.voting else [1.0]
    for t, m, dec, ctc in inputs:
        dec.x = ctc.x = encs[t][m]
        bs.weights[f'decoder_{t}_{m}'] = scale * w[t] * share[m] * (1 - c['ctc_weight'])
        bs.weights[f'ctc_{t}_{m}'] = scale * w[t] * share[m] * c['ctc_weight']
    hyps = bs(min((e[0] for e in encs), key=len))  # no text has more pieces than the shortest take has frames
    seen, out = set(), []
    for h in hyps:
        text = rec.tokens_to_text(h.yseq.tolist())
        if text in seen:
            continue
        seen.add(text)
        s = {k: float(v) for k, v in h.scores.items()}
        sc = {k: v for k, v in s.items() if not k.startswith(('decoder_', 'ctc_'))}
        for m in range(len(share)):
            for kind in ('decoder', 'ctc'):
                sc[kind + ('2' if m else '')] = sum(w[t] * s[f'{kind}_{t}_{m}'] for t in range(n))
        takes = [sum(share[m] * s[f'decoder_{t}_{m}'] for m in range(len(share))) for t in range(n)]
        out.append(dict(text=text, score=float(h.score), scores=sc, ntok=len(h.yseq) - 2, takes=takes))
        if len(out) >= nbest:
            break
    return out


# ---------- repeating only a phrase: the words left and right of it are kept as they stand ----------
@torch.no_grad()
def score(rec, toks, enc, lm=False, decoder=False):
    """Teacher-forced score of whole texts (lists of token ids) given one take: the lips' share of the beam's score;
    with lm=True also a list of language-model log-probabilities; with decoder=True the attention decoders' mean."""
    import torch.nn.functional as F
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    enc = enc if isinstance(enc, tuple) else (enc,)
    eos, n, L = len(rec.token_list) - 1, len(toks), max(len(t) for t in toks) + 1
    inp, tgt = torch.full((n, L), eos), torch.full((n, L), eos)
    valid = torch.zeros(n, L)
    for i, t in enumerate(toks):
        inp[i, 1:len(t) + 1] = tgt[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        valid[i, :len(t) + 1] = 1
    mask, a = subsequent_mask(L).unsqueeze(0), rec.cfg['ctc_weight']
    pick = lambda logits: (logits.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * valid).sum(1)
    total = torch.zeros(n); decs = []
    share = [1 - rec.second_weight, rec.second_weight] if rec.voting else [1.0]
    for m, e, w in zip(_models(rec), enc, share):
        dec = pick(m.decoder(inp, mask, e.unsqueeze(0).expand(n, *e.shape), None)[0])
        lp = m.ctc.log_softmax(e.unsqueeze(0)).transpose(0, 1).expand(-1, n, -1)
        loss = F.ctc_loss(lp, torch.tensor([x for t in toks for x in t], dtype=torch.long), torch.full((n,), lp.size(0)),
                          torch.tensor([len(t) for t in toks]), blank=0, reduction='none')
        decs.append(dec)
        total += w * ((1 - a) * dec - a * loss.clamp(max=1e4))  # a text too long for the clip: a very low score
    if decoder:
        return total.tolist(), (sum(decs) / len(decs)).tolist()
    if not lm:
        return total.tolist()
    net = rec.beam_search.scorers['lm']
    net = getattr(net, 'lm', net)
    h, _ = net.encoder(net.embed(inp), mask.expand(n, L, L))
    return total.tolist(), pick(net.decoder(h)).tolist()


@torch.no_grad()
def pool(rec, takes, nbest=10, top=20):
    """The app's way to read takes of one sentence together: every take has been read on its own already; each text in
    any of their lists gets the mean of its scores over all takes (Liberman, Yuan and Stolcke, ICASSP 2013, for audio).
    As good as one beam search over both takes (decode), and needs nothing from the search but its lists.
    takes: [(encoder output, n-best list of Recognizer.decode)]. Returns an n-best list like Recognizer.decode()."""
    n, w = len(takes), rec.beam_search.weights
    lip = lambda h: sum(w[k] * h['scores'][k] for k in LIP if k in h['scores'])
    texts = {}
    for _, nb in takes:
        for h in nb[:top]:
            if h['text'] and h.get('toks'): texts.setdefault(h['text'], h)
    if not texts:
        return []
    out = {t: dict(h, scores=dict(h['scores'])) for t, h in texts.items()}
    total = dict.fromkeys(texts, 0.0)
    dec = dict.fromkeys(texts, 0.0)
    for enc, nb in takes:
        # (a text as long as the take was cut off by the search, without the score of its end: scored again)
        limit = len(enc[0] if isinstance(enc, tuple) else enc)
        have = {h['text']: h for h in nb if h.get('toks') and texts.get(h['text'], {}).get('toks') == h['toks'] and len(h['toks']) < limit}
        missing = [t for t in texts if t not in have]
        if missing:
            sc, d = score(rec, [texts[t]['toks'] for t in missing], enc, decoder=True)
            for t, x, y in zip(missing, sc, d): total[t] += x / n; dec[t] += y / n
        for t, h in have.items():
            if t in total:
                total[t] += lip(h) / n
                s = h['scores']; dec[t] += (0.5 * (s['decoder'] + s['decoder2']) if 'decoder2' in s else s['decoder']) / n
    for t, h in out.items():
        rest = sum(w[k] * v for k, v in h['scores'].items() if k not in LIP and k in w)  # language model, vocabulary: once
        h['score'] = total[t] + rest
        h['scores'] = {**{k: v for k, v in h['scores'].items() if k not in LIP}, 'decoder': dec[t]}  # for quality.confidence
    return sorted(out.values(), key=lambda h: -h['score'])[:nbest]


def alike(rec, a, b):
    """How likely are two takes, (encoder output, n-best list) each, the same sentence? How much worse each take's lips
    explain the other take's readings than their own best one, per word piece; the worse of the two directions. 0 = no
    worse. Comparing the texts instead fails when both are misread (eval/r6_retake_same.py)."""
    out = []
    for (enc, own), (_, other) in ((a, b), (b, a)):
        own, other = [h for h in own if h.get('toks')][:1], [h for h in other if h.get('toks')][:10]
        if not own or not other:
            return float('-inf')
        s = score(rec, [h['toks'] for h in own + other], enc)
        out.append(min(0.0, max(s[1:]) - s[0]) / len(own[0]['toks']))
    return min(out)


class _InContext:
    """A scorer that reads the phrase as the continuation of the words left of it. When the phrase ends, it scores the
    first piece of the words right of it (or the end of the sentence)."""
    def __init__(self, scorer, left, after, eos):
        self.s, self.left, self.after, self.eos = scorer, torch.tensor(left, dtype=torch.long), after, eos

    def __call__(self, ys, xs):
        n = ys.size(0)
        full = torch.cat([ys[:, :1], self.left.expand(n, -1), ys[:, 1:]], 1)
        lp, _ = self.s.batch_score(full, [None] * n, xs)
        lp = lp.clone(); lp[:, self.eos] = lp[:, self.after]
        return lp


def _phrase_scorer(scorer, left, after, eos):
    from espnet.nets.scorer_interface import BatchScorerInterface

    class S(BatchScorerInterface):
        f = _InContext(scorer, left, after, eos)
        def init_state(self, x): return None
        def batch_init_state(self, x): return None
        def select_state(self, state, i, new_id=None): return None
        def batch_score(self, ys, states, xs): return self.f(ys, xs), [None] * ys.size(0)
    return S()


@torch.no_grad()
def decode_phrase(rec, enc, phrase_enc, left, right, tokens, extra=(), nbest=10, weight=1.0, take1=1.0):
    """The user repeated only the words between left and right (texts, '' for none). enc: the whole sentence's take,
    phrase_enc: the repeat. tokens: text -> token ids. extra: more readings of the phrase to consider (what the first
    take offered there). Search the phrase with both takes and the words on its left, then score each reading inside the
    whole sentence. Returns [dict(text, phrase, score)], best first. weight: the repeat's lips against the first take's."""
    from espnet.nets.batch_beam_search import BatchBeamSearch
    pair = lambda e: e if isinstance(e, tuple) else (e,)
    base, c, eos = rec.beam_search, rec.cfg, len(rec.token_list) - 1
    L, R = tokens(left) if left else [], tokens(right) if right else []
    after = R[0] if R else eos
    share = [1 - rec.second_weight, rec.second_weight] if rec.voting else [1.0]
    scorers, weights = {}, {}
    for m, (model, e1, e2) in enumerate(zip(_models(rec), pair(enc), pair(phrase_enc))):
        own, ctc, ctx = OwnInputDecoder(model.decoder), OwnInputCTC(model.ctc, model.eos), OwnInputDecoder(model.decoder)
        own.x = ctc.x = e2; ctx.x = e1
        scorers.update({f'p{m}': own, f'c{m}': ctc, f's{m}': _phrase_scorer(ctx, L, after, eos)})
        weights.update({f'p{m}': weight * share[m] * (1 - c['ctc_weight']), f'c{m}': weight * share[m] * c['ctc_weight'],
                        f's{m}': max(take1, 1e-9) * share[m]})
    scorers['lm'] = _phrase_scorer(base.scorers['lm'], L, after, eos); weights['lm'] = base.weights['lm']
    bs = BatchBeamSearch(beam_size=base.beam_size, vocab_size=base.n_vocab, weights=weights, scorers=scorers, sos=base.sos,
                         eos=base.eos, token_list=base.token_list, pre_beam_score_key='full').eval()
    found = [rec.tokens_to_text(h.yseq.tolist()) for h in bs(pair(phrase_enc)[0])[:20]]
    phrases = [p for p in dict.fromkeys(list(found) + list(extra)) if p]
    if not phrases:
        return []
    texts = [' '.join(x for x in (left, p, right) if x) for p in phrases]
    lips, lm = score(rec, [tokens(t) for t in texts], enc, lm=True)
    again = score(rec, [tokens(p) for p in phrases], phrase_enc)
    out = [dict(text=t, phrase=p, score=take1 * a + base.weights['lm'] * b + weight * r, first=a, lm=b, again=r)
           for t, p, a, b, r in zip(texts, phrases, lips, lm, again)]
    return sorted(out, key=lambda h: -h['score'])[:nbest]
