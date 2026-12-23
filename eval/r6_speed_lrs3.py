"""Old against new beam search (hush/beam.py) on cached LRS3 encoder outputs: same sentences, same WER, how much faster?
  python eval/r6_speed_lrs3.py [offset 0|300] [--n 200] [--float] [--words]     (cache: eval/ensemble_eval.py)"""
import os, sys, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, jiwer, pyarrow.parquet as pq
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
from hush.adapt import normalize_text as norm_text

ap = argparse.ArgumentParser(); ap.add_argument('offset', type=int, nargs='?', default=300); ap.add_argument('--n', type=int, default=200)
ap.add_argument('--float', action='store_true'); ap.add_argument('--words', action='store_true', help='with a personal word list')
a = ap.parse_args()
lab = pq.read_table('/home/user/data/lrs3test/p0.parquet', columns=['label'])['label'].to_pylist()[a.offset:a.offset + a.n]
c = torch.load(f'/home/user/data/enc2_cache_{a.offset}_200.pt'); E = list(zip(c['e1'], c['e2']))[:a.n]
rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=not a.float,
                 vocabulary=['Kubernetes', 'Postgres', 'staging', 'Hush', 'deploy'] if a.words else None)
out, sec = {False: [], True: []}, {False: 0.0, True: 0.0}
rec.decode(E[0])
for i, e in enumerate(E):
    for fast in ((False, True) if i % 2 else (True, False)):      # taking turns, so other load hits both
        rec.fast_search = fast; t = time.time(); nb = rec.decode((e[0].float(), e[1].float())); sec[fast] += time.time() - t
        out[fast].append(nb)
    print(f'\r{i + 1}/{len(E)}  old {sec[False] / (i + 1):.2f} s, new {sec[True] / (i + 1):.2f} s ', end='', file=sys.stderr, flush=True)
ref = [norm_text(x) for x in lab]
for f, name in ((False, 'old'), (True, 'new')):
    hyp = [norm_text(nb[0]['text']) if nb else '' for nb in out[f]]
    m = jiwer.process_words(ref, hyp)
    print(f'{name}: WER {100 * m.wer:.2f}% ({m.substitutions + m.deletions + m.insertions} errors), {sec[f] / len(E):.2f} s a clip')
same = sum(x[0]['text'] == y[0]['text'] for x, y in zip(out[False], out[True]))
lists = sum([h['text'] for h in x] == [h['text'] for h in y] for x, y in zip(out[False], out[True]))
print(f'same best sentence {same}/{len(E)}, same list of 10 {lists}/{len(E)}, largest difference of the best score',
      f'{max(abs(x[0]["score"] - y[0]["score"]) for x, y in zip(out[False], out[True])):.1e}', '| threads', torch.get_num_threads(), vars(a))
