"""Each third-model candidate alone on the first clips of split A: loads strictly, sensible text, speed, memory.
  python eval/third_sanity.py braven --n 20 [--beam 10]
For visper it also compares upper- and lower-case transcripts (its 21k vocabulary has both)."""
import sys, os, time, argparse, resource
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval import third_lib as T

ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--n', type=int, default=20)
ap.add_argument('--beam', type=int, default=10); ap.add_argument('--threads', type=int, default=2)
a = ap.parse_args(); torch.set_num_threads(a.threads)
t = time.time(); m = T.load(a.model); print(f'loaded in {time.time() - t:.1f}s', flush=True)
refs, beam, greedy, te, tb = [], [], [], [], []
case = {'upper': 0.0, 'lower': 0.0}
for i, v, ref in T.clips('A', a.n):
    t0 = time.time(); enc = m.encode(v); t1 = time.time()
    own = m.nbest(enc, beam=a.beam, n=1); t2 = time.time()
    refs.append(ref); beam.append(own[0] if own else ''); greedy.append(m.ctc_greedy(enc)); te.append(t1 - t0); tb.append(t2 - t1)
    extra = ''
    if a.model == 'visper':
        for c in case:
            m.case = c; s = m.score(enc, [ref]); case[c] += s[0][0]
        m.case = 'lower'; extra = f' | att(ref) upper/lower so far {case["upper"]:.1f}/{case["lower"]:.1f}'
    print(f'{i} enc {t1 - t0:.2f}s beam {t2 - t1:.2f}s\n  REF {ref}\n  HYP {beam[-1]}\n  CTC {greedy[-1]}{extra}', flush=True)
s = (f'[{a.model}] alone, split A first {a.n}: own beam {a.beam} (decoder + 0.1 CTC, no LM) WER {T.wer(refs, beam):.3f}, CTC greedy WER '
     f'{T.wer(refs, greedy):.3f}; encoder {sum(te[1:]) / max(1, len(te) - 1):.2f}s, beam search {sum(tb[1:]) / max(1, len(tb) - 1):.2f}s per sentence '
     f'({a.threads} threads, shared CPU); peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GB'
     + (f'; reference log-prob upper {case["upper"]:.1f} vs lower {case["lower"]:.1f}' if a.model == 'visper' else ''))
print(s)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'third_results.log'), 'a').write(s + '\n')
