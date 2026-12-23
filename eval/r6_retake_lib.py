"""Shared pieces of the retake study (eval/r6_retake_*.py, docs/research/r6_retake.md).

A *group* is one person saying one sentence several times: dict(id, person, sentence, ref, takes=[clip, ...]).
Decoding is the app's: two models voting, beam 20, CTC 0.1, language model 0.3, 8-bit decoders, hush/fast.py.
"""
import sys, os, json, glob, random, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.mbr_lib import load_decoders, score_all

OUT = '/home/user/data/retake'
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_retake_results.log')
W = dict(decoder=0.45, decoder2=0.45, ctc=0.05, ctc2=0.05)
LM = 0.3

GRID = dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'), \
    dict(a='AT', b='BY', i='IN', w='WITH'), None, \
    dict(zip('123456789z', 'ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE ZERO'.split())), dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')


def grid_text(code):
    return ' '.join(c.upper() if g is None else g[c] for g, c in zip(GRID, code))


def folder(dataset):
    return 'lombard' if dataset == 'lombardg' else dataset


def use_grammar(rec):
    """Lombard Grid's six-word pattern in place of the language model: 4 x 4 x 4 x 25 x 10 x 4 sentences, all equally
    likely. What is left is what the lips say (the app's language model has no use for BIN WHITE WITH V SIX SOON)."""
    from espnet.nets.scorer_interface import BatchScorerInterface
    slots = [list(g.values()) if g else [c for c in 'ABCDEFGHIJKLMNOPQRSTUVXYZ'] for g in GRID]
    paths = [[tuple(tokens(rec, w)) for w in g] for g in slots]
    for g in paths: assert not any(a != b and b[:len(a)] == a for a in g for b in g), 'a word is the start of another'
    n, eos, memo = len(rec.token_list), len(rec.token_list) - 1, {}

    def allowed(prefix):
        if prefix not in memo:
            k, i, ok = 0, 0, True
            while ok and k < len(paths):
                w = next((w for w in paths[k] if prefix[i:i + len(w)] == w), None)
                if w is None: break
                i += len(w); k += 1
            rest = prefix[i:]; v = torch.full((n,), -1e6)
            nxt = [eos] if k == len(paths) else [w[len(rest)] for w in paths[k] if w[:len(rest)] == rest]
            v[nxt] = 0.0; memo[prefix] = v
        return memo[prefix]

    class Grammar(BatchScorerInterface):
        def init_state(self, x): return None
        def batch_init_state(self, x): return None
        def select_state(self, state, i, new_id=None): return None
        def batch_score(self, ys, states, xs): return torch.stack([allowed(tuple(y[1:].tolist())) for y in ys]), [None] * len(ys)
    b = rec.beam_search
    b.scorers['lm'] = b.full_scorers['lm'] = Grammar(); b.weights['lm'] = 1.0


def groups(dataset):
    """Groups with at least two takes ready, in a fixed random order (so any finished part is a fair sample)."""
    dataset = folder(dataset)
    if os.path.exists(f'{OUT}/{dataset}/manifest.json'):   # written by the data set's own script (MEAD, open video)
        g = json.load(open(f'{OUT}/{dataset}/manifest.json'))
    else:
        from eval.r6_retake_prep import PLAN
        from eval.e2e_cremad import SENT
        have = {f[:-3] for f in os.listdir(f'{OUT}/{dataset}') if f.endswith('.pt')}
        none = {f[:-5] for f in os.listdir(f'{OUT}/{dataset}') if f.endswith('.none')}
        g = [dict(id=k, person=k.split('_')[0], sentence=k.split('_')[1], takes=[t for t in v if t in have],
                  ref=(SENT.get if dataset == 'cremad' else grid_text)(k.split('_')[1]))
             for k, v in PLAN[dataset]() if all(t in have or t in none for t in v)]
        return [x for x in g if len(x['takes']) >= 2]
    g = [x for x in g if len(x['takes']) >= 2]
    random.Random(0).shuffle(g)
    return g


def half(person):
    """'tune' or 'report', by person, fixed."""
    return 'tune' if random.Random('half' + person).random() < 0.4 else 'report'


def enc(dataset, clip):
    d = torch.load(f'{OUT}/{folder(dataset)}/{clip}.pt')
    return d['e1'].float().clone(), d['e2'].float().clone()


def dist(a, b):
    a, b = a.split(), b.split(); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def conf(h):
    from hush.quality import confidence
    return confidence(h)


def tokens(rec, text):
    import sentencepiece as spm
    from hush.bias import SPM
    if not hasattr(rec, '_sp'):
        rec._sp = spm.SentencePieceProcessor(model_file=SPM); rec._ix = {t: i for i, t in enumerate(rec.token_list)}
    return [rec._ix.get(p, 1) for p in rec._sp.encode(text, out_type=str)]


def boot(rows, a, b, by=None, n=10000, seed=0):
    """Paired bootstrap of WER(b) - WER(a). rows: dicts with n (words) and error counts; by: resample these units."""
    units = collections.defaultdict(lambda: [0, 0, 0])
    for i, r in enumerate(rows):
        u = units[r[by] if by else i]; u[0] += r['n']; u[1] += r[a]; u[2] += r[b]
    m = np.array(list(units.values()), float)
    ix = np.random.default_rng(seed).integers(0, len(m), (n, len(m)))
    s = m[ix].sum(1); d = 100 * (s[:, 2] - s[:, 1]) / s[:, 0]
    return 100 * (m[:, 2].sum() - m[:, 1].sum()) / m[:, 0].sum(), *np.percentile(d, [2.5, 97.5])
