"""Text -> USR 2.0 unigram1000 token ids, without the SentencePiece .model (it is not published).

Per word ('▁'+WORD), Viterbi over the 1047 known units maximising the sum of piece log-probabilities, like
SentencePiece's unigram encoder. The piece log-probabilities are estimated from piece counts in the official
LRS3-test token ids shipped with RAVEn (raven/data_paths/test_with_tags_counts_unigram1000.csv), EXCLUDING every
sentence of the evaluation splits (LRS3 p0.parquet clips 0-199 and 300-499), so nothing is fitted on the sentences
we score. Build the counts with `python -m eval.usr2_tok --build`; check agreement with `--check`.
"""
import os, sys, json, math
from functools import lru_cache

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'usr2net')
UNITS = os.path.join(D, 'unigram1000_units.txt')
COUNTS = os.path.join(D, 'unigram1000_counts.json')
RAVEN_CSV = '/home/user/data/usr/src/raven/data_paths/test_with_tags_counts_unigram1000.csv'
TOKENS = ['<blank>'] + [l.split()[0] for l in open(UNITS).read().splitlines()] + ['<eos>']
IDX = {t: i for i, t in enumerate(TOKENS)}
UNK = IDX['<unk>']
MAXLEN = max(len(t) for t in TOKENS)
_counts = json.load(open(COUNTS)) if os.path.exists(COUNTS) else {}
_tot = sum(_counts.values()) + 0.5 * len(TOKENS)
LOGP = {t: math.log((_counts.get(t, 0) + 0.5) / _tot) for t in TOKENS}


@lru_cache(maxsize=200000)
def word_ids(w):
    s = '\u2581' + w
    n = len(s)
    best = [(-1e18, ())] * (n + 1)
    best[0] = (0.0, ())
    for j in range(1, n + 1):
        for i in range(max(0, j - MAXLEN), j):
            p = s[i:j]
            if p in IDX and best[i][0] > -1e17:
                c = best[i][0] + LOGP[p]
                if c > best[j][0]:
                    best[j] = (c, best[i][1] + (IDX[p],))
        if best[j][0] < -1e17 and best[j - 1][0] > -1e17:  # unknown character
            best[j] = (best[j - 1][0] - 20.0, best[j - 1][1] + (UNK,))
    return list(best[n][1])


def encode(text):
    return [t for w in text.upper().split() for t in word_ids(w)]


def decode(ids):
    return ''.join(TOKENS[i] for i in ids if 0 < i < len(TOKENS) - 1).replace('\u2581', ' ').strip()


def _raven_rows():
    for l in open(RAVEN_CSV):
        ids = [int(x) for x in l.strip().split(',')[3].split()]
        yield decode(ids), ids


def _eval_refs():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import pyarrow.parquet as pq
    t = pq.read_table('/home/user/data/lrs3test/p0.parquet', columns=['label']).to_pylist()
    return {t[i]['label'].upper().strip() for i in list(range(0, 200)) + list(range(300, 500))}


if __name__ == '__main__':
    ev = _eval_refs()
    if '--build' in sys.argv:
        from collections import Counter
        c = Counter(); n = 0
        for txt, ids in _raven_rows():
            if txt in ev: continue
            n += 1; c.update(TOKENS[i] for i in ids)
        json.dump(dict(c), open(COUNTS, 'w')); print('counts from', n, 'sentences (eval sentences excluded)')
    if '--check' in sys.argv:
        for name, keep in (('held-out (eval refs)', lambda t: t in ev), ('fit rows', lambda t: t not in ev)):
            ok = n = 0
            for txt, ids in _raven_rows():
                if keep(txt): n += 1; ok += encode(txt) == ids
            print(f'{name}: {ok}/{n} sentences tokenised exactly like the official ids')
