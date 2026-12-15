"""Re-decode saved Hush CREMA-D mouth crops with different decoder settings."""
import sys, os, glob, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer
from eval.e2e_cremad import SENT
from hush.recognizer import Recognizer
ap = argparse.ArgumentParser(); ap.add_argument('--beam', type=int, default=20); ap.add_argument('--tta', action='store_true'); a = ap.parse_args()
torch.set_num_threads(4); rec = Recognizer(beam=a.beam); refs, hyps = [], []; t0 = time.time()
for f in sorted(glob.glob('/home/user/data/cremad_crops/*_NEU_XX.npy')):
    c = np.load(f); refs.append(SENT[os.path.basename(f).split('_')[1]]); hyps.append(rec(c, nbest=1, tta=a.tta)[0]['text'] or '<e>')
out = dict(tag=f'cremad_redecode_b{a.beam}{"_tta" if a.tta else ""}', n=len(refs), wer=round(jiwer.wer(refs, hyps), 4),
           sentence_exact=round(float(np.mean([r == h for r, h in zip(refs, hyps)])), 3), sec_per_clip=round((time.time() - t0) / len(refs), 2))
print(json.dumps(out)); open('eval/results.jsonl', 'a').write(json.dumps(out) + '\n')
