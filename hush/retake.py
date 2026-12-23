"""Two looks at the same sentence, decoded together (docs/research/r6_retake.md).

Two takes of the same words have different timing, so their video frames cannot be averaged. The attention decoder
does not care about time: at every step of the beam search each take gives log-probabilities for the next word piece
(from its own encoder output, with its own CTC prefix score), and they are added, as hush/ensemble.py does for two
models. The language model, the user's vocabulary and the personal language model count once.
"""
import torch

from hush.ensemble import OwnInputCTC, OwnInputDecoder

LIP = ('decoder', 'ctc', 'decoder2', 'ctc2')  # the scorers of hush/ensemble.py that look at the video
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
    hyps = bs(max((e[0] for e in encs), key=len))  # the longest take sets the limit on the number of pieces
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
