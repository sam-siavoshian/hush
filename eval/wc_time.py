"""What word slots add to the time of one sentence in the app, on the cached split-B lists (no model loaded):
  1. hush.app.Hush._word_edit: the words of 40 candidates as typed (casing) + the confusion network.
  2. the recogniser returning 40 texts instead of 10: 30 more token-to-text conversions.

    python eval/wc_time.py            # prints and appends to eval/wc_results.log
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.wc_lib import DATA, SPLITS
from hush import wordnet

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wc_results.log')


def out(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')


def main():
    from hush.app import Hush
    from hush.recognizer import Recognizer, B
    app = Hush.__new__(Hush); app.forms = {'db': 'DB', 'api': 'API', 'kubernetes': 'Kubernetes'}
    rec = Recognizer.__new__(Recognizer)
    units = os.path.join(os.path.dirname(B), '..', 'pipelines', 'tokens', 'unigram5000_units.txt')
    rec.token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
    eos = len(rec.token_list) - 1
    build, total, conv, nflag, nslot = [], [], [], 0, 0
    for l in open(f'{DATA}/nbest_{SPLITS["B"]}_200.jsonl'):
        hs = sorted((h for h in json.loads(l)['hyps'] if 'fused' in h['rank']), key=lambda h: h['rank']['fused'])[:wordnet.DEPTH]
        t = time.perf_counter()
        r = dict(cands=[(app._words(h['text']), h['beam']['fused']) for h in hs])
        we = app._word_edit(r, app.format(hs[0]['text']))
        total.append((time.perf_counter() - t) * 1000); build.append(r['words_ms'])
        assert we is not None
        nflag += sum(s['flag'] for s in we.slots); nslot += len(we.slots)
        t = time.perf_counter()
        for h in hs[10:]: rec.tokens_to_text([eos] + h['toks'] + [eos])
        conv.append((time.perf_counter() - t) * 1000)
    out('\n################ time added per sentence by word slots (eval/wc_time.py; split B, one thread, no model) ################')
    q = lambda x: f'median {np.median(x):.2f} ms, 95th percentile {np.percentile(x, 95):.2f} ms, max {max(x):.2f} ms'
    out(f'settings: method={wordnet.METHOD}, depth={wordnet.DEPTH}, T={wordnet.TEMPERATURE}, flag below {wordnet.FLAG}')
    out(f'network alone (wordnet.WordEdit):                 {q(build)}')
    out(f'words of {wordnet.DEPTH} candidates as typed + network:       {q(total)}')
    out(f'texts of candidates 11-{wordnet.DEPTH} (tokens to text):       {q(conv)}')
    out(f'slots shown per sentence {nslot / len(total):.1f}, flagged {nflag / len(total):.1f}')


if __name__ == '__main__':
    main()
