"""One sentence cut in two by a pause: should both takes be read as one? (docs/research/r6_join.md)

Used by --join-pauses in hush/app.py. The rule was chosen on 13 speakers and checked on 15 others: the first text must look
unfinished to the language model, and the joint reading must score clearly better than the two readings together.
"""
import numpy as np

UNFINISHED = -2.0   # log P(the sentence ends here | first text): below this it looks unfinished
GAIN = 4.0          # score of the joint reading minus both separate scores: above this the joint text is used
GAP_S = 2.1         # between the end of the first take's video and the start of the second's: 3 s without lip movement
MAX_S = 10.0        # longer joint clips were not tested
LEAD = 7            # frames (25 a second) of rest left out before the second take: 0.3 s of its 0.6 s are kept


def end_logp(rec, toks):
    """Language model: log-probability that the sentence ends after these word pieces."""
    import torch
    lm = rec.beam_search.scorers['lm']; lm = getattr(lm, 'lm', lm); eos = len(rec.token_list) - 1   # without a personal language model on top
    y = torch.tensor([[eos] + list(toks)]); mask = torch.ones(y.size(1), y.size(1), dtype=torch.bool).tril().unsqueeze(0)
    with torch.no_grad():
        return float(torch.log_softmax(lm.decoder(lm.encoder(lm.embed(y), mask)[0][:, -1]), -1)[0, eos])   # 2-D: the quantized layer takes no 1-D input


def candidate(a, b):
    """Could takes a and b (dicts with span: camera time of first and last frame, and crops) be one sentence?"""
    return bool(a.get('span') and b.get('span')) and 0 <= b['span'][0] - a['span'][1] <= GAP_S and len(a['crops']) + len(b['crops']) - LEAD <= MAX_S * 25


def clip(a, b):
    return np.concatenate([a, b[LEAD:]])


def better(joint, a, b):
    """joint, a, b: the best reading of each clip, with its score."""
    return joint['score'] - a['score'] - b['score'] > GAIN
