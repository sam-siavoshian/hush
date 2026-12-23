"""8-bit weights round differently when other hypotheses share the batch. Is the new search's 8-bit result as close to
32-bit as the old search's 8-bit result?  (needs the --ref files of r6_speed_parity.py, 32-bit and --q8, stride 4)"""
import glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jiwer, numpy as np, torch
from eval.r6_speed_data import OUT, encoded, load
from eval.r6_speed_parity import compare
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer


def ref(tag):
    d = {}
    for f in glob.glob(f'{OUT}/ref_{tag}.[0-9]*.pkl'): d.update(pickle.load(open(f, 'rb')))
    return {k: v[0] for k, v in d.items()}


if __name__ == '__main__':
    full, old = ref('b20'), ref('b20_q8'); R = {n: r for n, k, c, r in load()}
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True)
    new = {n: rec.decode(encoded(n)) for n in old if n in full}; ks = list(new)
    wer = lambda d: jiwer.wer([R[k] for k in ks], [d[k][0]['text'] or '-' for k in ks])
    print(f'{len(ks)} clips; WER 32-bit {wer(full):.4f}, old 8-bit {wer(old):.4f}, new 8-bit {wer(new):.4f}')
    for name, d in (('old 8-bit', old), ('new 8-bit', new)):
        c = [compare(full[k], d[k]) for k in ks]
        e = [h['score'] - s['score'] for k in ks for h in d[k] for s in full[k] if h['text'] == s['text']]
        print(f'{name} against 32-bit: same best text {sum(x["best"] for x in c)}, score error mean {np.mean(e):+.3f}, spread {np.std(e):.3f}')
