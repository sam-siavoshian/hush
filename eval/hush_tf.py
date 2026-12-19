"""Teacher-forced Hush scores for ANY text (not only texts Hush's beam search found), so candidates from another
recogniser (e.g. USR 2.0's own n-best) can be ranked on the same scale as Hush's n-best.

For a text: decoder and CTC log-likelihoods of both voting models and the subword LM, each including <eos>, and
total = sum(weight * score) with the beam search's own weights. For a hypothesis Hush's beam found, total should
equal its beam score up to tokenisation differences (checked by `python -m eval.hush_tf`)."""
import os, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SPM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'spm', 'unigram5000.model')


class HushTF:
    def __init__(self, rec):
        import sentencepiece as spm
        self.rec, self.sp = rec, spm.SentencePieceProcessor(model_file=SPM)
        self.idx = {t: i for i, t in enumerate(rec.token_list)}
        self.eos = len(rec.token_list) - 1
        self.weights = dict(rec.beam_search.weights)
        self.lm = rec.beam_search.scorers.get('lm')

    def ids(self, text):
        return [self.idx.get(p, self.idx['<unk>']) for p in self.sp.encode(text.upper(), out_type=str)] if text.strip() else []

    def _batch(self, ids):
        B, L = len(ids), max(len(i) for i in ids) + 1
        ys_in = torch.full((B, L), self.eos, dtype=torch.long); ys_out = torch.full((B, L), -1, dtype=torch.long)
        for b, t in enumerate(ids):
            ys_in[b, 1:len(t) + 1] = torch.tensor(t, dtype=torch.long)
            ys_out[b, :len(t)] = torch.tensor(t, dtype=torch.long); ys_out[b, len(t)] = self.eos
        return ys_in, ys_out, ys_out >= 0

    def _att(self, model, enc, ys_in, ys_out, pad):
        from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
        mask = pad.unsqueeze(-2) & subsequent_mask(ys_in.shape[1]).unsqueeze(0)
        logits, _ = model.decoder(ys_in, mask, enc.unsqueeze(0).expand(len(ys_in), *enc.shape), None)
        lp = torch.log_softmax(logits, -1)
        return (lp.gather(2, ys_out.clamp(min=0).unsqueeze(-1)).squeeze(-1) * pad).sum(1)

    @staticmethod
    def _ctc(ctc, enc, ids):
        clp = ctc.log_softmax(enc.unsqueeze(0)); T, B = clp.shape[1], len(ids)
        flat = torch.tensor([x for t in ids for x in t], dtype=torch.long)
        v = -F.ctc_loss(clp.transpose(0, 1).expand(T, B, clp.shape[-1]), flat, torch.full((B,), T, dtype=torch.long),
                        torch.tensor([len(t) for t in ids]), blank=0, reduction='none')
        return torch.where(torch.isfinite(v), v, torch.full_like(v, -1e4))

    def _lm(self, ys_in, ys_out, pad):
        lm = self.lm
        x = ys_in.clone(); x[~pad] = 0  # LM masks id 0
        from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
        m = (x != 0).unsqueeze(-2) & subsequent_mask(x.shape[1]).unsqueeze(0)
        h, _ = lm.encoder(lm.embed(x), m)
        lp = torch.log_softmax(lm.decoder(h), -1)
        return (lp.gather(2, ys_out.clamp(min=0).unsqueeze(-1)).squeeze(-1) * pad).sum(1)

    @torch.no_grad()
    def score(self, enc, texts):
        """enc: what rec.encode(crops) returns (a tensor, or a pair when two models vote)."""
        e1, e2 = enc if isinstance(enc, tuple) else (enc, None)
        ids = [self.ids(t) for t in texts]
        ys_in, ys_out, pad = self._batch(ids)
        s = dict(decoder=self._att(self.rec.model, e1, ys_in, ys_out, pad), ctc=self._ctc(self.rec.model.ctc, e1, ids))
        if e2 is not None and 'decoder2' in self.weights:
            s['decoder2'] = self._att(self.rec.model2, e2, ys_in, ys_out, pad); s['ctc2'] = self._ctc(self.rec.model2.ctc, e2, ids)
        if self.lm is not None and self.weights.get('lm', 0):
            s['lm'] = self._lm(ys_in, ys_out, pad)
        tot = sum(self.weights.get(k, 0) * v for k, v in s.items())
        if self.weights.get('length_bonus'):
            tot = tot + self.weights['length_bonus'] * torch.tensor([len(i) for i in ids], dtype=torch.float)
        return [dict(total=float(tot[b]), **{k: float(v[b]) for k, v in s.items()}, ntok=len(ids[b])) for b in range(len(ids))]


if __name__ == '__main__':  # check against cached beam scores
    import json
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from eval.usr_clips import load
    torch.set_num_threads(2)
    rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True); tf = HushTF(rec)
    rows = [json.loads(l) for l in open('/home/user/data/usr/nbest_prod_0_200.jsonl')][:8]
    clips = load('A')
    for r in rows:
        v, _ = clips[r['i']]
        out = tf.score(rec.encode(v), [h['text'] for h in r['nbest']])
        for h, o in zip(r['nbest'][:3], out[:3]):
            print(f"{h['score']:9.3f} beam  {o['total']:9.3f} forced | " + ' '.join(f"{k} {h['scores'][k]:.2f}/{o[k]:.2f}" for k in h['scores']) + f" | {h['text']}")
