"""Make synthetic training examples with the lip channel (eval/r6_corrector_channel.py):
(context, n-best list with scores) -> truth. Resumable: appends to the output, skips sentence ids already done.

    python eval/r6_corrector_gen.py --part train --n 100000 --procs 4 --out /home/user/data/corr/syn_train.jsonl
    python eval/r6_corrector_gen.py --lmscore /home/user/data/corr/syn_train.jsonl     # add beam-LM scores (stage 2)

Stage 1 is plain Python (the decoder) in --procs processes; stage 2 runs the beam LM over every candidate in large
batches, then re-sorts each list by the full score (visual + 0.3 * beam LM) as the beam does.
"""
import argparse, os, sys, json, random, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

DATA = '/home/user/data/corr'
MIX = dict(soda=0.4, wildchat=0.3, oasst=0.15, dolly=0.15)


def pick(part, n, seed=0):
    """n sentences from the part, mixed by source, each with up to 3 preceding sentences of its document."""
    from eval.r6_corrector_split import load
    rng = random.Random(seed); out = []
    for src, share in MIX.items():
        rows = load(src, part, with_doc=True)
        prev = {}
        ctx = []
        for i, (doc, s) in enumerate(rows):
            ctx.append(' '.join(x for d, x in rows[max(0, i - 3):i] if d == doc))
        idx = rng.sample(range(len(rows)), min(len(rows), int(n * share)))
        out += [dict(id=f'{src}:{i}', src=src, truth=rows[i][1], context=ctx[i]) for i in idx]
    rng.shuffle(out)
    return out


RANGES = dict(noise=(0.08, 0.45), diff_a=(0.5, 1.5), dele=(0.02, 0.10), ins=(0.01, 0.06), burst=(0.0, 0.3),
              c_same=(0.6, 2.0), lm_w=(0.3, 1.0), word_bonus=(0.0, 2.0))


def random_params(rng):
    """Channel settings drawn over a wide range (domain randomisation): the corrector should not depend on one guess."""
    p = {k: rng.uniform(*v) for k, v in RANGES.items()}
    c = p.pop('c_same')
    p['c_sim'] = (0.0, c, c + 1.4, c + 2.8, c + 4.8)
    return p


def work(args):
    rows, params, seed = args
    from eval.r6_corrector_channel import build_lexicon, Params, nbest_for
    lex = build_lexicon(); rng = random.Random(seed); out = []
    for r in rows:
        if params == 'random':
            pr = random_params(rng)
        else:  # the fitted channel, jittered a little so the corrector does not depend on the exact fit
            pr = dict(params, noise=params.get('noise', 0.16) * rng.uniform(0.7, 1.3), word_bonus=params.get('word_bonus', 2.0) + rng.uniform(-0.5, 0.5))
        nb = nbest_for(r['truth'], lex, Params(**pr), rng, beam_lm=None, nbest=20)
        if nb: out.append(dict(r, nbest=nb, params=pr))
    return out


def stage1(a):
    params = 'random' if a.params == 'random' else json.load(open(a.params)) if a.params and os.path.exists(a.params) else {}
    rows = pick(a.part, a.n, a.seed)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['id'] for l in open(a.out)}
    rows = [r for r in rows if r['id'] not in done]
    print(len(rows), 'to make', flush=True)
    from multiprocessing import Pool
    chunks = [(rows[i:i + 50], params, a.seed * 1000003 + i) for i in range(0, len(rows), 50)]
    with Pool(a.procs) as pool, open(a.out, 'a') as f:
        for k, res in enumerate(pool.imap_unordered(work, chunks)):
            for r in res: f.write(json.dumps(r) + '\n')
            f.flush()
            if k % 20 == 0: print(f'{(k + 1) * 50} done', flush=True)


def stage2(path, beam_lm_w=0.3, threads=4):
    import torch
    torch.set_num_threads(threads)
    from eval.r6_corrector_lm import BeamLM
    blm = BeamLM()
    rows = [json.loads(l) for l in open(path)]
    texts = sorted({h['text'] for r in rows for h in r['nbest'] if 'lm' not in h['scores'] or h['scores']['lm'] == 0.0},
                   key=len)
    print(len(texts), 'candidate texts to score', flush=True)
    lp = {}
    for i in range(0, len(texts), 2048):
        for t, v in zip(texts[i:i + 2048], blm.logprob(texts[i:i + 2048], bs=128)): lp[t] = float(v)
        print(i, flush=True)
    with open(path + '.tmp', 'w') as f:
        for r in rows:
            for h in r['nbest']:
                if h['text'] in lp:
                    h['scores']['lm'] = lp[h['text']]
                h['score'] = 0.5 * (h['scores']['vis1'] + h['scores']['vis2']) + beam_lm_w * h['scores']['lm']
            r['nbest'].sort(key=lambda h: -h['score'])
            r['nbest'] = r['nbest'][:10]
            f.write(json.dumps(r) + '\n')
    os.replace(path + '.tmp', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='train'); ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--procs', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--params', default=f'{DATA}/channel_params.json'); ap.add_argument('--out')
    ap.add_argument('--lmscore'); ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    if a.lmscore: stage2(a.lmscore, threads=a.threads)
    else: stage1(a)
