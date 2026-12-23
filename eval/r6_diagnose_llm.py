"""What can language knowledge settle?   Two jobs, both resumable, both with Qwen2.5 (0.5B or 1.5B) and the true text before the clip.

score  log P of the app's first 10 sentences, of the truth, and of the mixtures of truth and first guess (patch.jsonl), with
       100 words of true context and without: how often would a language model hand the win to the truth if the truth were
       always among the candidates?
floor  a perfect lip reader with nothing but look-alike classes: the true sentence is turned into its string of lip classes
       WITHOUT word boundaries, and the model must find the words again. Position-synchronous beam search over all
       dictionary words that fit the string (wordfreq zipf >= 1.5); every surviving partial sentence is scored exactly.

    lane.sh long python eval/r6_diagnose_llm.py score --model 0.5B
    lane.sh long python eval/r6_diagnose_llm.py floor --model 0.5B --map mid --ctx 1 --n 120
"""
import sys, os, json, time, argparse, collections, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_diagnose_lib import *
from hush.llm import to_sentence_case

FRESH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_diagnose_fresh.txt')


class LM:
    def __init__(s, size):
        os.environ['HF_HUB_OFFLINE'] = '1'
        from transformers import AutoModelForCausalLM, AutoTokenizer
        n = f'Qwen/Qwen2.5-{size}'; s.tok = AutoTokenizer.from_pretrained(n); s.m = AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval(); s.bos = s.tok.eos_token

    @torch.no_grad()
    def read(s, ctx):
        ids = s.tok(s.bos + ctx, add_special_tokens=False)['input_ids']; o = s.m(input_ids=torch.tensor([ids]), use_cache=True)
        return o.past_key_values, o.logits[0, -1].float().log_softmax(-1), len(ids)

    @torch.no_grad()
    def forward(s, state, seqs, last=False):
        """Sum of log P of each token list after the context; with last=True also the next-token distribution."""
        past, first, n = state; B, L = len(seqs), max(map(len, seqs))
        x = torch.tensor([q + [0] * (L - len(q)) for q in seqs]); m = torch.tensor([[1] * len(q) + [0] * (L - len(q)) for q in seqs])
        past = copy.deepcopy(past); past.batch_repeat_interleave(B)
        lg = s.m(input_ids=x, attention_mask=torch.cat([torch.ones(B, n, dtype=torch.long), m], 1), past_key_values=past).logits.float().log_softmax(-1)
        lp = first[x[:, 0]].clone()
        if L > 1: lp = lp + (lg[:, :-1].gather(2, x[:, 1:, None])[..., 0] * m[:, 1:]).sum(1)
        return (lp, lg[torch.arange(B), m.sum(1) - 1]) if last else lp


    @torch.no_grad()
    def extend(s, state, seqs, new):
        """seqs whose last new[k] tokens are one word, the first of them already counted: log P of the others, and the next-token
        distribution. The vocabulary softmax runs only where it is needed."""
        past, first, n = state; B, L = len(seqs), max(map(len, seqs))
        x = torch.tensor([q + [0] * (L - len(q)) for q in seqs]); m = torch.tensor([[1] * len(q) + [0] * (L - len(q)) for q in seqs])
        past = copy.deepcopy(past); past.batch_repeat_interleave(B)
        h = s.m.model(input_ids=x, attention_mask=torch.cat([torch.ones(B, n, dtype=torch.long), m], 1), past_key_values=past).last_hidden_state
        at = [(b, j) for b, q in enumerate(seqs) for j in range(len(q) - new[b], len(q))]
        lg = s.m.lm_head(h[[b for b, _ in at], [j for _, j in at]]).float().log_softmax(-1); lp = torch.zeros(B); nx = [None] * B
        for r, (b, j) in enumerate(at):
            if j == len(seqs[b]) - 1: nx[b] = r
            else: lp[b] += lg[r, seqs[b][j + 1]]
        return lp, lg[nx]


def context(i):
    c = CTXS.get(str(i), {}).get('b', ''); return ' '.join(c.split()[-100:])


def score(lm, a):
    out = f'{D}/llm_{a.model}.jsonl'; done = rows(out); T = rows(f'{D}/truth.jsonl'); P = rows(f'{D}/patch.jsonl'); nb = nbest()
    with open(out, 'a') as f:
        for i in sorted(T):
            if i in done: continue
            texts = list(dict.fromkeys([T[i]['hyp'], T[i]['ref']] + [h['text'] for h in nb[i]['hyps'][:10]] + (P[i]['texts'] if i in P else [])))[:80]; r = dict(i=i, texts=texts); c = context(i)
            for k, cx in (('ctx', c), ('plain', '')):
                if k == 'ctx' and not c: r[k] = None; continue
                st = lm.read(cx); sq = [lm.tok((' ' if cx else '') + to_sentence_case(t) + '.', add_special_tokens=False)['input_ids'] for t in texts]
                r[k] = [round(x, 3) for b in range(0, len(sq), 40) for x in lm.forward(st, sq[b:b + 40]).tolist()]
            f.write(json.dumps(r) + '\n'); f.flush()


def vocabulary(mp):
    from wordfreq import zipf_frequency
    v = collections.defaultdict(set)
    for w, ps in cmu().items():
        if re.fullmatch(r"[A-Z]+('[A-Z]+)?", w) and (len(w) > 1 or w in 'AIO') and zipf_frequency(w.lower(), 'en') >= 1.5:
            for p in ps: v[''.join(chr(97 + mp[x]) for x in p)].add(w)
    return v


def floor(lm, a):
    m = MAPS[a.map]; cls = sorted(set(m.values())); mp = {k: cls.index(v) for k, v in m.items()}; voc = vocabulary(mp); longest = max(map(len, voc))
    tag = f'{a.model}_{a.map}_' + ('fresh' if a.fresh else f'ctx{a.ctx}'); out = f'{D}/floor_{tag}.jsonl'; done = rows(out); T = rows(f'{D}/truth.jsonl')
    ids = [i for i in np.random.default_rng(0).permutation(sorted(T)).tolist() if context(i)][:a.n]; cache = {}
    def tk(w, start): 
        if (w, start) not in cache:
            t = to_sentence_case(w) if start else (w.capitalize() if w == 'I' or w.startswith("I'") else w.lower()); t = "I'" + t[2:].lower() if w.startswith("I'") else t
            cache[w, start] = lm.tok((' ' if (a.ctx or not start) else '') + t, add_special_tokens=False)['input_ids']
        return cache[w, start]
    if a.fresh:         # sentences no language model has read (eval/r6_diagnose_fresh.txt); no context
        S = [l.strip().upper() for l in open(FRESH) if l.strip()]; T = {k: dict(ref=x) for k, x in enumerate(S)}; ids = sorted(T)
    with open(out, 'a') as f:
        for i in ids:
            if i in done: continue
            t0 = time.time(); ref = T[i]['ref'].split(); s = ''.join(''.join(chr(97 + mp[x]) for x in phones(w)[0]) for w in ref); st = lm.read(context(i) if a.ctx and not a.fresh else '')
            stack = collections.defaultdict(dict); stack[0][()] = (0.0, [], 0.0, 0); best = None
            for p in range(len(s) + 1):
                if p == 0: H = [((), [], 0.0)]; nx = st[1][None]
                else:
                    q = sorted(stack[p].items(), key=lambda kv: -kv[1][0])[:a.beam * 2]; stack.pop(p, None)
                    if not q: continue
                    lp, nx = lm.extend(st, [v[1] for _, v in q], [v[3] for _, v in q]); lp = lp + torch.tensor([v[2] for _, v in q]); o = lp.argsort(descending=True)[:a.beam]
                    H = [(q[j][0], q[j][1][1], float(lp[j])) for j in o.tolist()]; nx = nx[o]
                    if p == len(s): best = H; break
                fit = [(p + n, w) for n in range(1, min(longest, len(s) - p) + 1) for w in voc.get(s[p:p + n], ())]
                if not fit: continue
                for h, (ws, tl, sc) in enumerate(H):
                    tt = [tk(w, not ws) for _, w in fit]; x1 = (nx[h, [t[0] for t in tt]] + sc).tolist()
                    for (e, w), t, v in zip(fit, tt, x1): stack[e].setdefault(ws + (w,), (v - 1.5 * (len(t) - 1), tl + t, v, len(t)))
                for e in {e for e, _ in fit}:
                    if len(stack[e]) > 400: stack[e] = dict(sorted(stack[e].items(), key=lambda kv: -kv[1][0])[:100])
            hyp = list(best[0][0]) if best else []; ln = float(lm.forward(st, [sum((tk(w, k == 0) for k, w in enumerate(ref)), [])])[0])
            r = dict(i=i, ref=' '.join(ref), hyp=' '.join(hyp), e=edits(hyp, ref), n=len(ref), lp_hyp=best[0][2] if best else None, lp_ref=ln, top=[' '.join(b[0]) for b in (best or [])[:10]], sec=round(time.time() - t0, 1))
            f.write(json.dumps(r) + '\n'); f.flush(); print(tag, i, r['sec'], r['e'], r['n'], '|', r['ref'], '|', r['hyp'], flush=True)


def report():
    print('FLOOR: words wrong when the lip classes are seen perfectly (Qwen2.5-0.5B), split by whether the search missed a truth that scored higher')
    for t in ('mid_ctx1', 'mid_ctx0', 'mid_fresh', 'coarse_ctx1', 'coarse_fresh'):
        r = [json.loads(l) for l in open(f'{D}/floor_0.5B_{t}.jsonl')]; e = np.array([x['e'] for x in r]); n = np.array([x['n'] for x in r]); lo, hi = boot(e, n, [x['i'] if 'fresh' in t else meta()[x['i']]['talk'] for x in r])
        s = np.array([x['e'] > 0 and x['lp_ref'] > x['lp_hyp'] for x in r]); p = lambda v: 100 * v.sum() / n.sum()
        print(f"  {t:13s} {len(r):3d} clips {n.sum():4d} words  {p(e):5.1f}% ({lo:.1f} to {hi:.1f})   model prefers another sentence {p(e * ~s):5.1f}% ({(e * ~s > 0).sum()} sentences)   search missed the truth {p(e * s):5.1f}% ({s.sum()})")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('job', choices=['score', 'floor', 'report']); ap.add_argument('--model', default='0.5B'); ap.add_argument('--map', default='mid'); ap.add_argument('--ctx', type=int, default=1)
    ap.add_argument('--fresh', action='store_true'); ap.add_argument('--n', type=int, default=120); ap.add_argument('--beam', type=int, default=12); a = ap.parse_args()
    if a.job == 'report': report(); sys.exit()
    a.ctx = 0 if a.fresh else a.ctx; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
    CTXS = json.load(open('/home/user/data/cursorctx/contexts.json')); (score if a.job == 'score' else floor)(LM(a.model), a)
