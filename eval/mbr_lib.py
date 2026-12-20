"""Shared code for the MBR / system-combination experiments (eval/mbr_*.py).

Loading: the experiments decode from cached encoder outputs (/home/user/data/enc2_cache_{offset}_200.pt, made by
eval/ensemble_eval.py), so the two encoders (most of the 2 x 1 GB) are never loaded: about 1 GB of private memory.
Decoding is otherwise the app's: two models voting, beam 20, CTC 0.1, LM 0.3, 8-bit decoders and LM, hush/fast.py.
"""
import os, sys, json, gc, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F

DATA = '/home/user/data/mbr'
SPLITS = {'A': 0, 'B': 300}          # tune on A (clips 0-199), report on B (clips 300-499)
W = dict(decoder=0.45, decoder2=0.45, ctc=0.05, ctc2=0.05, lm=0.3)   # the app's fused score


def _light_model(path, n_tokens, train_args, second=False):
    """E2E without its encoder; remaining weights file-backed (mmap + assign)."""
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from hush.ensemble import map_keys
    m = E2E(n_tokens, train_args)
    m.encoder = None
    gc.collect()
    sd = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    if second: sd = map_keys(sd)
    m.load_state_dict({k: v for k, v in sd.items() if not k.startswith('encoder.')}, assign=True)
    for p in m.parameters(): p.requires_grad_(False)
    return m.eval()


def load_decoders(beam=20, quantize=True):
    """A hush Recognizer with both models' decoders and CTC heads but no encoders; .decode() works as in the app.
    Also returns single-model beam searches (same settings) for model 1 and model 2."""
    from hush.recognizer import Recognizer, B, _quantize
    from hush.ensemble import SECOND_MODEL
    from hush.fast import speed_up
    from pipelines.model import get_beam_search_decoder
    rec = Recognizer.__new__(Recognizer)
    conf = f'{B}/models/LRS3_V_WER19.1/model.json'
    args = json.load(open(conf)); args = args if isinstance(args, dict) else args[2]
    rec.train_args = argparse.Namespace(**args); rec.accel = None
    units = os.path.join(os.path.dirname(B), '..', 'pipelines', 'tokens', 'unigram5000_units.txt')
    rec.token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
    rec.device = rec.enc_device = 'cpu'
    rec.model = _light_model(f'{B}/models/LRS3_V_WER19.1/model.pth', len(rec.token_list), rec.train_args)
    rec.model2 = _light_model(SECOND_MODEL, len(rec.token_list), rec.train_args, second=True)
    rec.second_weight = 0.5; rec.voting = True
    rec._orig, rec._orig2 = {}, {}; rec.adapter_loaded = False; rec.beam_search = None
    rec.cfg = dict(beam=beam, ctc_weight=0.1, lm_weight=0.3, penalty=0.0)
    rec.quantize = quantize
    for m in rec.models():
        speed_up(m)
        if quantize: _quantize(m.decoder)
    rec.lm_files = (f'{B}/language_models/lm_en_subword/model.pth', f'{B}/language_models/lm_en_subword/model.json')
    rec.set_vocabulary([], 1.0)
    singles = []
    for m in rec.models():
        bs = get_beam_search_decoder(m, rec.token_list, *rec.lm_files, 0.0, 0.1, 0.3, beam)
        bs.scorers['lm'] = rec.beam_search.scorers['lm']; bs.full_scorers['lm'] = rec.beam_search.scorers['lm']  # share one LM
        singles.append(bs.eval())
    return rec, singles


def hyps_of(rec, hyps):
    """All ended hypotheses of a beam search, best first, one per text: (tokens without sos/eos, text, score, parts)."""
    seen, out = set(), []
    for h in hyps:
        y = h.yseq.tolist()
        text = rec.tokens_to_text(y)
        if text in seen: continue
        seen.add(text)
        out.append(dict(toks=[int(t) for t in y[1:-1]] if y[-1] == len(rec.token_list) - 1 else [int(t) for t in y[1:]],
                        text=text, score=float(h.score), scores={k: float(v) for k, v in h.scores.items()}))
    return out


@torch.no_grad()
def score_all(rec, tok_lists, e1, e2):
    """Teacher-forced scores of complete hypotheses under every scorer of the fused search: per hypothesis a dict
    decoder, decoder2, ctc, ctc2, lm (log-probabilities of the whole sequence including <eos>)."""
    eos = len(rec.token_list) - 1
    n = len(tok_lists); L = max(len(t) for t in tok_lists) + 1
    inp = torch.full((n, L), eos, dtype=torch.long); tgt = torch.full((n, L), eos, dtype=torch.long)
    valid = torch.zeros(n, L, dtype=torch.bool)
    for i, t in enumerate(tok_lists):
        inp[i, 1:len(t) + 1] = torch.tensor(t, dtype=torch.long); tgt[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        valid[i, :len(t) + 1] = True
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    mask = subsequent_mask(L).unsqueeze(0)
    out = [dict() for _ in range(n)]

    def put(name, logits):
        lp = logits.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        for i, v in enumerate((lp * valid).sum(1).tolist()): out[i][name] = v
    for name, m, e in (('decoder', rec.model, e1), ('decoder2', rec.model2, e2)):
        mem = e.unsqueeze(0).expand(n, *e.shape)
        put(name, m.decoder(inp, mask, mem, None)[0])
        lp = m.ctc.log_softmax(e.unsqueeze(0)).transpose(0, 1).expand(-1, n, -1)      # (T, n, V)
        lens = torch.tensor([len(t) for t in tok_lists])
        flat = torch.tensor([x for t in tok_lists for x in t], dtype=torch.long)
        loss = F.ctc_loss(lp, flat, torch.full((n,), lp.size(0), dtype=torch.long), lens, blank=0, reduction='none', zero_infinity=False)
        for i, v in enumerate(loss.tolist()): out[i]['ctc' + name[7:]] = -v if v < 1e9 else -1e10
    lm = rec.beam_search.scorers['lm']
    emb = lm.embed(inp)
    h, _ = lm.encoder(emb, mask.expand(n, L, L))
    put('lm', lm.decoder(h))
    return out


def fused(sc, w=W):
    return sum(w[k] * sc[k] for k in w)


def load_split(split):
    """Rows written by eval/mbr_nbest.py for split 'A' or 'B'."""
    return [json.loads(l) for l in open(f'{DATA}/nbest_{SPLITS[split]}_200.jsonl')]


# ---------- MBR core ----------
import numpy as np


def _edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def word_distances(word_lists):
    """Symmetric matrix of word edit distances between hypotheses (lists of words)."""
    n = len(word_lists)
    try:  # rapidfuzz (installed with jiwer) is ~50x faster; plain Python otherwise, same numbers
        from rapidfuzz.distance import Levenshtein
        f = Levenshtein.distance
    except Exception:
        f = _edit
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = f(word_lists[i], word_lists[j])
    return d


def posteriors(scores, temperature=1.0):
    s = np.asarray(scores, dtype=np.float64) / max(temperature, 1e-6)
    p = np.exp(s - s.max())
    return p / p.sum()


def mbr_pick(dist, post, scores=None):
    """Index with the lowest expected distance; ties go to the higher score (else the earlier entry)."""
    risk = dist @ post
    best = np.flatnonzero(risk <= risk.min() + 1e-9)
    if len(best) > 1 and scores is not None:
        return int(best[np.argmax(np.asarray(scores)[best])])
    return int(best[0])
