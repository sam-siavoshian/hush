"""Two lip-reading models voting together. A second, independently trained Auto-AVSR model (same architecture
and tokens, different training data and run) adds its decoder and CTC scores to the beam search, so each word is
chosen by both models. Model files: setup_hush.sh downloads it to benchmarks/LRS3/models/auto_avsr_20.3/.
"""
import os
import torch
from espnet.nets.scorer_interface import BatchScorerInterface
from espnet.nets.scorers.ctc import CTCPrefixScorer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECOND_MODEL = os.path.join(ROOT, 'benchmarks', 'LRS3', 'models', 'auto_avsr_20.3', 'vsr_trlrs2lrs3vox2avsp_base.pth')


def map_keys(sd):
    """auto_avsr parameter names -> the names of the E2E class the main model uses."""
    out = {}
    for k, v in sd.items():
        if k.startswith('frontend.'):
            k = 'encoder.' + k
        elif k.startswith('proj_encoder.'):
            k = 'encoder.embed.0.' + k[len('proj_encoder.'):]
        out[k] = v
    return out


def load_second_model(path, n_tokens, train_args):
    """Load an auto_avsr checkpoint into the same E2E class (only the parameter names differ)."""
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    sd = torch.load(path, map_location='cpu', weights_only=True)  # weights only: a checkpoint cannot run code
    model = E2E(n_tokens, train_args)
    model.load_state_dict(map_keys(sd))  # strict: any mismatch is an error, not a silently broken model
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


class OwnInputDecoder(BatchScorerInterface):
    """Second model's attention decoder, attending to its own encoder output instead of the beam's x."""
    def __init__(self, decoder):
        self.dec, self.x = decoder, None

    def init_state(self, x):
        return self.dec.init_state(self.x)

    def batch_init_state(self, x):
        return self.dec.batch_init_state(self.x)

    def select_state(self, state, i, new_id=None):
        return self.dec.select_state(state, i, new_id)

    def score(self, y, state, x):
        return self.dec.score(y, state, self.x)

    def batch_score(self, ys, states, xs):
        return self.dec.batch_score(ys, states, self.x.unsqueeze(0).expand(ys.size(0), *self.x.shape))


class OwnInputCTC(CTCPrefixScorer):
    """Second model's CTC prefix scorer over its own encoder output."""
    x = None

    def init_state(self, x):
        return super().init_state(self.x)

    def batch_init_state(self, x):
        return super().batch_init_state(self.x)


def build_beam_search(rec, model2, weight2=0.5, extra_scorers=None):
    """Beam search where decoder and CTC scores are shared between rec.model and model2 (weight2 = model2's share).
    Returns (beam_search, set_second_input)."""
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from pipelines.model import get_beam_search_decoder
    c = rec.cfg
    base = get_beam_search_decoder(rec.model, rec.token_list, *rec.lm_files, c['penalty'], c['ctc_weight'], c['lm_weight'], c['beam'])
    dec2, ctc2 = OwnInputDecoder(model2.decoder), OwnInputCTC(model2.ctc, model2.eos)
    w = dict(base.weights)
    scorers = dict(base.scorers, decoder2=dec2, ctc2=ctc2)
    w['decoder2'], w['ctc2'] = w['decoder'] * weight2, w['ctc'] * weight2
    w['decoder'], w['ctc'] = w['decoder'] * (1 - weight2), w['ctc'] * (1 - weight2)
    for k, (s, wt) in (extra_scorers or {}).items():
        scorers[k] = s; w[k] = wt
    bs = BatchBeamSearch(beam_size=base.beam_size, vocab_size=base.n_vocab, weights=w, scorers=scorers,
                         sos=base.sos, eos=base.eos, token_list=base.token_list, pre_beam_score_key='full')

    def set_second_input(enc2):
        dec2.x = enc2; ctc2.x = enc2
    return bs.eval(), set_second_input
