"""Read the rest of a sentence again once the user has settled its beginning (docs/research/r6_lattice.md).

When the user corrects a word, everything up to that word is known to be right. The search then starts from those words
instead of from nothing, so the later words are chosen knowing them. The encoders do not run again: the beam search
continues on the encoder outputs of the sentence.
"""
import torch
from espnet.nets.scorer_interface import BatchScorerInterface

NEVER = -1e10
BEAM = 10      # the settled words leave less to search: as many key presses saved as with 20, in less time


class Forced(BatchScorerInterface):
    """Lets only the given pieces through, then demands a new word (or the end), then lets everything through."""
    never_adds = True     # only ever takes points away (hush/beam.py may drop hypotheses that cannot win any more)

    def __init__(self, word_starts, eos):
        super().__init__()
        self.prefix = []
        self.free = torch.zeros(len(word_starts))
        self.new_word = torch.where(torch.tensor(word_starts), 0.0, NEVER); self.new_word[eos] = 0.0

    def init_state(self, x): return None
    def batch_init_state(self, x): return None
    def select_state(self, state, i, new_id=None): return None

    def batch_score(self, ys, states, xs):
        k = ys.size(1) - 1
        if k < len(self.prefix):
            row = torch.full_like(self.free, NEVER); row[self.prefix[k]] = 0.0
        else:
            row = self.new_word if k and k == len(self.prefix) else self.free
        return row.unsqueeze(0).expand(ys.size(0), -1), [None] * ys.size(0)


class PrefixReader:
    """Beam search continued from settled words. Borrows the recognizer's scorers (nothing is loaded or copied)."""
    def __init__(self, rec, beam=BEAM):
        from espnet.nets.batch_beam_search import BatchBeamSearch
        self.rec, bs = rec, rec.beam_search
        self.forced = Forced([t.startswith('▁') for t in rec.token_list], bs.eos)
        self.bs = BatchBeamSearch(beam_size=min(bs.beam_size, beam), vocab_size=bs.n_vocab, weights=dict(bs.weights, forced=1.0),
                                  scorers=dict(bs.scorers, forced=self.forced), sos=bs.sos, eos=bs.eos,
                                  token_list=bs.token_list, pre_beam_score_key='full').eval()
        self.fast, engine = None, rec.fast_engine() if hasattr(rec, 'fast_engine') else None
        if engine is not None:       # hush/beam.py: the same networks, the threads and what was learned about their pace
            from hush.beam import FastBeamSearch
            f = self.fast = FastBeamSearch.__new__(FastBeamSearch); f.__dict__.update(engine.__dict__)
            f.bs, f.parts = self.bs, dict(engine.parts, forced=('bias', self.forced, None))
            f.depth = float('inf')      # as measured: the whole list, however far below the best

    def _set(self, enc):
        if isinstance(enc, tuple):
            if self.rec.voting: self.rec._set_second(enc[1])
            enc = enc[0]
        return enc

    @torch.no_grad()
    def read(self, enc, prefix, nbest=40):
        """enc: Recognizer.encode's output. prefix: word pieces of the settled words. Same result as Recognizer.decode:
        [{text, score, scores, toks}], best first, every text beginning with the settled words."""
        x = self._set(enc); self.forced.prefix = list(prefix)
        ended = self.fast(x, nbest) if self.fast is not None else self._espnet(x, len(prefix))
        out, seen = [], set()
        for h in sorted(ended, key=lambda h: -float(h.score)):
            y = h.yseq.tolist(); text = self.rec.tokens_to_text(y)
            if text in seen or float(h.score) < NEVER / 2: continue
            seen.add(text)
            out.append(dict(text=text, score=float(h.score), toks=[t for t in y[1:] if t != self.bs.eos],
                            scores={k: float(v) for k, v in h.scores.items() if k != 'forced'}, ntok=len(y) - 2))
            if len(out) >= nbest: break
        return out

    def _espnet(self, enc, settled):
        """The same with espnet's search, for scorers hush/beam.py does not know."""
        from espnet.nets.e2e_asr_common import end_detect
        bs, run, ended = self.bs, self.bs.init_hyp(enc), []; maxlen = max(enc.shape[0], settled + 1)
        for i in range(maxlen):
            best = bs.search(run, enc)
            if i < settled:       # one sentence is alive here; the others broke the rule
                run = bs._batch_select(best, [0]); continue
            best = bs._batch_select(best, [k for k in range(len(best)) if best.score[k] > NEVER / 2])
            run = bs.post_process(i, maxlen, 0.0, best, ended)
            if len(run) == 0 or end_detect([h.asdict() for h in ended], i): break
        return ended

    def score(self, enc, toks):
        """The search's score of one whole sentence (word pieces), to compare what stands with what was read."""
        from hush.rescore import SentenceScorer
        sc = SentenceScorer(self.rec); sc.set_input(enc)
        total = sc.total(sc.score([toks])[0]); ys = torch.tensor([[self.bs.sos, *toks, self.bs.eos]])
        for k, s in self.bs.scorers.items():      # the bonus for the user's own words (hush/bias.py)
            if hasattr(s, 'terminal'):
                state = [None]
                for i in range(1, ys.size(1)):
                    v, state = s.batch_score(ys[:, :i], state, None); total += self.bs.weights[k] * float(v[0, ys[0, i]])
        return total
