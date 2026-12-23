"""Check the references by ear, with a larger recognizer than the two that made them.

  python eval/r6_openbench_verify.py run [--n 60] [--seed 1] [--splits dev,report,sealed]   # Whisper large-v3 on a random sample
  python eval/r6_openbench_verify.py show
Whisper large-v3 hears each clip's own sound. Its disagreement with our text counts both its errors and ours, so it is an upper
estimate; `show` prints every disagreement so that a person (or a third opinion) can decide who is right.
"""
import sys, os, json, argparse, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, LISTS, normalize, edits
from eval.r6_openbench_build import B, jload, jdump

ap = argparse.ArgumentParser(); ap.add_argument('step'); ap.add_argument('--n', type=int, default=60); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--splits', default='dev,report,sealed')
a = ap.parse_args(); P = f'{B}/verify.json'; st = jload(P, {})
if a.step == 'run':
    from faster_whisper import WhisperModel
    C = [json.loads(l) for s in a.splits.split(',') for l in open(f'{B}/sealed.jsonl' if s == 'sealed' else f'{LISTS}/{s}.jsonl')]
    C = [C[i] for i in np.random.default_rng(a.seed).permutation(len(C))[:a.n]]; m = WhisperModel('large-v3', device='cpu', compute_type='int8', cpu_threads=4)
    for c in C:
        if c['id'] in st: continue
        x = np.frombuffer(subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', f'{DATA}/clips/{c["id"]}.mp4', '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16).astype(np.float32) / 32768
        st[c['id']] = dict(split=c['split'], ref=normalize(c['text']), large=normalize(' '.join(s.text for s in m.transcribe(np.pad(x, 8000), language='en', beam_size=5, condition_on_previous_text=False)[0]))); jdump(P, st)
e = sum(edits(v['ref'], v['large']) for v in st.values()); w = sum(len(v['ref'].split()) for v in st.values())
print(f'{len(st)} clips, {w} words, {e} words differ from Whisper large-v3 ({100 * e / max(w, 1):.1f}%), {sum(v["ref"] != v["large"] for v in st.values())} clips with a difference')
for k, v in st.items():
    if v['ref'] != v['large']: print(k if v['split'] != 'sealed' else 'sealed clip', '\n   ref  ', v['ref'], '\n   large', v['large'])
