"""Benchmark the VSR model on LRS3 test clips, optionally simulating capture degradations."""
import sys, os, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, cv2, jiwer
import pyarrow.parquet as pq
from pipelines.model import AVSR
from pipelines.data.transforms import VideoTransform

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_clips(n, offset=0, path='/home/user/data/lrs3test/p0.parquet'):
    t = pq.read_table(path, columns=['video', 'label']).slice(offset, n).to_pylist()
    return [(np.array(r['video'], dtype=np.uint8), r['label'].upper()) for r in t]

def degrade(v, scale=1.0, jpeg=None, src_fps=25.0, jitter=0.0, rng=None):
    """Simulate a capture chain on a 96x96 aligned mouth crop sequence."""
    out = []
    for f in v:
        if scale < 1.0:
            s = max(8, int(round(96 * scale)))
            f = cv2.resize(f, (s, s), interpolation=cv2.INTER_AREA)
            if jpeg:
                _, b = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, jpeg]); f = cv2.imdecode(b, cv2.IMREAD_GRAYSCALE)
            f = cv2.resize(f, (96, 96), interpolation=cv2.INTER_LINEAR)
        elif jpeg:
            _, b = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, jpeg]); f = cv2.imdecode(b, cv2.IMREAD_GRAYSCALE)
        if jitter > 0:
            dx, dy = rng.normal(0, jitter, 2)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            f = cv2.warpAffine(f, M, (96, 96), borderMode=cv2.BORDER_REPLICATE)
        out.append(f)
    v = np.stack(out)
    if src_fps != 25.0:
        # camera sampled at src_fps; frames are then (wrongly) treated as 25 fps
        n = int(round(len(v) * src_fps / 25.0))
        idx = np.round(np.linspace(0, len(v) - 1, n)).astype(int)
        v = v[idx]
    return v

class Model:
    def __init__(self, beam=40, ctc_weight=0.1, lm_weight=0.3, penalty=0.0, nbest=1, lm=True):
        b = os.path.join(ROOT, 'benchmarks/LRS3')
        self.m = AVSR('video', f'{b}/models/LRS3_V_WER19.1/model.pth', f'{b}/models/LRS3_V_WER19.1/model.json',
                      f'{b}/language_models/lm_en_subword/model.pth' if lm else None,
                      f'{b}/language_models/lm_en_subword/model.json' if lm else None,
                      penalty, ctc_weight, lm_weight, beam, 'cpu')
        self.tf = VideoTransform(speed_rate=1)
    def __call__(self, v):
        return self.m.infer(self.tf(torch.tensor(v)))

def wer(refs, hyps):
    return jiwer.wer(refs, [h if h.strip() else '<empty>' for h in hyps])

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=50); ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--scale', type=float, default=1.0); ap.add_argument('--jpeg', type=int, default=None)
    ap.add_argument('--fps', type=float, default=25.0); ap.add_argument('--jitter', type=float, default=0.0)
    ap.add_argument('--beam', type=int, default=40); ap.add_argument('--lm_weight', type=float, default=0.3)
    ap.add_argument('--ctc_weight', type=float, default=0.1); ap.add_argument('--penalty', type=float, default=0.0)
    ap.add_argument('--tag', default='run'); ap.add_argument('--show', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(4)
    clips = load_clips(a.n, a.offset); model = Model(a.beam, a.ctc_weight, a.lm_weight, a.penalty)
    rng = np.random.default_rng(0); refs, hyps = [], []; t0 = time.time()
    for v, ref in clips:
        hyp = model(degrade(v, a.scale, a.jpeg, a.fps, a.jitter, rng))
        refs.append(ref); hyps.append(hyp)
        if a.show: print(f'REF: {ref}\nHYP: {hyp}\n')
    w = wer(refs, hyps)
    res = dict(tag=a.tag, n=a.n, wer=round(w, 4), word_acc=round(1 - w, 4), sec_per_clip=round((time.time() - t0) / a.n, 2), **{k: v for k, v in vars(a).items() if k not in ('show', 'tag', 'n')})
    print(json.dumps(res))
    with open(os.path.join(ROOT, 'eval/results.jsonl'), 'a') as f: f.write(json.dumps(res) + '\n')
    with open(os.path.join(ROOT, f'eval/hyps_{a.tag}.json'), 'w') as f: json.dump(list(zip(refs, hyps)), f, indent=0)
