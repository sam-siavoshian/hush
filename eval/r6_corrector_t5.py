"""A small trained corrector: flan-t5 (Apache 2.0) reads the text before and the lip reader's n-best list with score
gaps, and writes the sentence. Used three ways (r6/corrector):
  choose   log P(candidate | input) for each n-best candidate -> a feature for picking a whole sentence
  slots    the same for paths through the word confusion network (hush/wordnet.py): word-slot choice
  rewrite  its own beam search proposes sentences; the lip models must then score them well (constrained rewriting)

    python eval/r6_corrector_t5.py train --data syn_train.jsonl --out /home/user/data/corr/t5_small --steps 20000
"""
import argparse, os, sys, json, time, random, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch

BASE = 'google/flan-t5-small'
K = 5           # candidates shown
CTX_WORDS = 30  # words of preceding text shown


def fmt(context, nbest, k=K):
    """nbest: [{'text', 'score'}] best first. Gaps are the score difference to the first guess, rounded."""
    top = nbest[0]['score']
    parts = [f'{i + 1}. {h["text"].lower()} ({int(round(top - h["score"]))})' for i, h in enumerate(nbest[:k])]
    ctx = ' '.join(context.lower().split()[-CTX_WORDS:]) if context else '-'
    return f'before: {ctx} | lips: ' + ' ; '.join(parts)


class Corrector:
    def __init__(self, path=BASE, dtype=torch.float32, threads=4):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.m = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.float32).eval()
        self.dtype = dtype

    def enc(self, texts, n=384):
        # lengths padded to multiples of 64: few distinct shapes, so the CPU kernels' caches stay small
        return self.tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=n, pad_to_multiple_of=64)

    @torch.no_grad()
    def score(self, src, cands):
        """Sum log P(candidate | src) for each candidate (lower-cased); one encoder pass."""
        x = self.enc([src])
        with torch.autocast('cpu', dtype=self.dtype, enabled=self.dtype != torch.float32):
            eo = self.m.get_encoder()(**x)
            y = self.tok([c.lower() for c in cands], return_tensors='pt', padding=True).input_ids
            n = len(cands)
            hs = eo.last_hidden_state.expand(n, -1, -1)
            out = self.m(encoder_outputs=(hs,), attention_mask=x.attention_mask.expand(n, -1), labels=y)
        lp = torch.log_softmax(out.logits.float(), -1).gather(2, y.clamp(min=0)[..., None])[..., 0]
        return (lp * (y != self.tok.pad_token_id)).sum(1).numpy()

    @torch.no_grad()
    def generate(self, src, n=5):
        x = self.enc([src])
        with torch.autocast('cpu', dtype=self.dtype, enabled=self.dtype != torch.float32):
            g = self.m.generate(**x, num_beams=n, num_return_sequences=n, max_new_tokens=48, output_scores=True,
                                return_dict_in_generate=True)
        return [(self.tok.decode(s, skip_special_tokens=True).upper(), float(sc))
                for s, sc in zip(g.sequences, g.sequences_scores)]


def examples(path, shuffle_k=True, seed=0):
    rng = random.Random(seed)
    for l in open(path):
        r = json.loads(l)
        yield fmt(r.get('context', ''), r['nbest']), r['truth'].lower()


def train(a):
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    c = Corrector(a.init if a.init else BASE, threads=a.threads); m = c.m; m.train()
    rows = []
    for p in a.data.split(','):
        rows += list(examples(p))
    print(len(rows), 'examples', flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    os.makedirs(a.out, exist_ok=True); step = 0
    ck = f'{a.out}/train_state.pt'
    if os.path.exists(ck):
        st = torch.load(ck, weights_only=False); m.load_state_dict(st['m']); opt.load_state_dict(st['opt']); step = st['step']
        print('resumed at', step, flush=True)
    rng = random.Random(step); t0 = time.time(); run = []
    while step < a.steps:
        b = [rows[rng.randrange(len(rows))] for _ in range(a.bs)]
        x = c.enc([s for s, _ in b]); y = c.tok([t for _, t in b], return_tensors='pt', padding=True, pad_to_multiple_of=16).input_ids
        y[y == c.tok.pad_token_id] = -100
        lr = a.lr * min(1, (step + 1) / 300) * max(0.05, 1 - step / a.steps)
        for g in opt.param_groups: g['lr'] = lr
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bool(a.bf16)):
            loss = m(**x, labels=y).loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        step += 1; run.append(loss.item())
        if step % 50 == 0:
            print(f'step {step} loss {np.mean(run[-50:]):.3f} {(time.time() - t0) / len(run):.2f}s/step', flush=True)
        if step % a.save == 0 or step == a.steps:
            torch.save(dict(m=m.state_dict(), opt=opt.state_dict(), step=step), ck + '.tmp'); os.replace(ck + '.tmp', ck)
            m.save_pretrained(a.out); c.tok.save_pretrained(a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd')
    ap.add_argument('--data'); ap.add_argument('--out'); ap.add_argument('--init', default='')
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--save', type=int, default=500)
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--bf16', type=int, default=1)
    a = ap.parse_args()
    if a.cmd == 'train': train(a)
