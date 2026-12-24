"""Fit the synthetic lip channel to real decodes: run the channel with a few settings on dictation-style dev
sentences, compare the statistics of its n-best lists with those of real n-best lists (eval/r6_corrector_stats.py),
keep the closest. The real reference here is the open benchmark's dev part (tuning data).

    python eval/r6_corrector_fit.py --real /home/user/data/corr/real_obdev.jsonl --n 150 --out channel_fit.jsonl
"""
import argparse, os, sys, json, random, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

# statistic -> weight in the distance (scaled roughly by how well 92 real clips pin it down)
TARGET_W = dict(wer=1.0, gap=1.5, exact=1.0, bad50=1.0, phrase_share=0.5, div_mean_wer_vs_top=1.5, len_ratio=1.0,
                homophene_of_single_subs=0.5, single_sub_share=0.5)


def summarise(s):
    s = dict(s); s['gap'] = s['wer'] - s['oracle10']; return s


def dist(a, b):
    return sum(w * abs(a[k] - b[k]) for k, w in TARGET_W.items())


def real_stats(path):
    from eval.r6_corrector_stats import stats
    from eval.openbench import normalize as N
    from eval.r6_corrector_eval import vis
    rows = [json.loads(l) for l in open(path)]
    return summarise(stats([(N(r['ref']), [N(h['text']) for h in r['hyps']]) for r in rows], vis))


def syn_stats(params, sents, seed=0):
    from eval.r6_corrector_channel import build_lexicon, Params, nbest_for
    from eval.r6_corrector_stats import stats
    from eval.r6_corrector_eval import vis
    global _blm
    lex = build_lexicon(); rng = random.Random(seed); P = Params(**params)
    pairs = []
    for s in sents:
        nb = nbest_for(s, lex, P, rng, beam_lm=_blm, nbest=10)
        if nb: pairs.append((s, [h['text'] for h in nb]))
    return summarise(stats(pairs, vis))


_blm = None

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--real', required=True); ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--out', default='/home/user/data/corr/channel_fit.jsonl'); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--round', type=int, default=1)
    a = ap.parse_args()
    import torch; torch.set_num_threads(a.threads)
    from eval.r6_corrector_lm import BeamLM
    from eval.r6_corrector_gen import pick
    _blm = BeamLM()
    real = real_stats(a.real)
    print('real', {k: round(v, 3) for k, v in real.items()}, flush=True)
    sents = [r['truth'] for r in pick('dev', a.n * 2, seed=1)][:a.n]
    grid = []
    if a.round == 1:   # coarse: noise, word bonus, how much the lips show beyond the mouth shape, prior weight
        for noise, wb, cs, lmw in itertools.product((0.15, 0.25, 0.35), (1.0, 2.0, 3.0), (0.8, 1.6), (0.4, 0.8)):
            grid.append(dict(noise=noise, word_bonus=wb, c_sim=(0.0, cs, cs + 1.4, cs + 2.8, cs + 4.8), lm_w=lmw))
        random.Random(0).shuffle(grid)
    else:              # round 2, around the best of round 1: spread of sentence difficulty
        for noise, lmw, da in [(0.1, 0.8, 2.0), (0.14, 0.8, 2.0), (0.1, 0.8, 4.0), (0.14, 0.8, 4.0), (0.1, 0.6, 2.0), (0.07, 0.8, 4.0)]:
            grid.append(dict(noise=noise, word_bonus=2.0, c_sim=(0.0, 1.6, 3.0, 4.4, 6.4), lm_w=lmw, diff_a=da))
    done = [json.loads(l) for l in open(a.out)] if os.path.exists(a.out) else []
    seen = {json.dumps(d['params'], sort_keys=True) for d in done}
    with open(a.out, 'a') as f:
        for p in grid:
            if json.dumps(p, sort_keys=True) in seen: continue
            s = syn_stats(p, sents)
            d = dist(s, real)
            f.write(json.dumps(dict(params=p, stats=s, dist=d)) + '\n'); f.flush()
            print(round(d, 3), p, {k: round(s[k], 3) for k in TARGET_W}, flush=True)
