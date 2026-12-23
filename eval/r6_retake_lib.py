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


def groups(dataset):
    """Groups with at least two takes ready, in a fixed random order (so any finished part is a fair sample)."""
    if os.path.exists(f'{OUT}/{dataset}/manifest.json'):   # written by the data set's own script (MEAD, open video)
        g = json.load(open(f'{OUT}/{dataset}/manifest.json'))
    else:
        by = collections.defaultdict(list)
        for f in sorted(glob.glob(f'{OUT}/{dataset}/*.pt')):
            k = os.path.basename(f)[:-3]; p = k.split('_')
            by[(p[0], p[1] if dataset == 'cremad' else p[2])].append(k)
        if dataset == 'cremad':
            from eval.e2e_cremad import SENT
            text = SENT.get
        else:
            text = grid_text
        g = [dict(id=f'{p}_{s}', person=p, sentence=s, ref=text(s), takes=v) for (p, s), v in by.items()]
        for x in g:
            random.Random(x['id']).shuffle(x['takes'])     # which take is "first" is chance
            if dataset == 'lombard': x['takes'].sort(key=lambda k: k.split('_')[1] == 'l')   # plain first, then Lombard
    g = [x for x in g if len(x['takes']) >= 2]
    random.Random(0).shuffle(g)
    return g


def half(person):
    """'tune' or 'report', by person, fixed."""
    return 'tune' if random.Random('half' + person).random() < 0.4 else 'report'


def enc(dataset, clip):
    d = torch.load(f'{OUT}/{dataset}/{clip}.pt')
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
