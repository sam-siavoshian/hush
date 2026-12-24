"""Do the faster encoder engines (hush/accel.py) reproduce PyTorch on real clips, down to the words typed?

    eval/accel_parity.py enc --model 0 ; ... enc --model 1 ; ... decode ; ... summary     (each under the heavy lock)

For LRS3-test clips (split A) and both of the app's models, compares with the plain PyTorch encoders:
  buckets   the masked encoder on clips padded to a bucket length (what MPS / Core ML run)
  onnx      the exported ONNX graph in ONNX Runtime (CPU)
  coreml    the converted Core ML 16-bit package, executed op by op with eval/accel_mil.py (first --k clips)
  half      the masked encoder with 16-bit weights AND 16-bit arithmetic in PyTorch (first --k clips): the closest
            thing on Linux to what the Mac GPU / Neural Engine compute
and decodes each variant with the app's beam search (two models, beam 20, 8-bit) to count changed sentences.
Staged so that only one encoder is in memory at a time; every stage resumes. Summary goes to eval/accel_results.log.
"""
import argparse, copy, json, os, sys, time, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'accel_parity.jsonl')
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'accel_results.log')


def edits(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[-1], len(r)


CACHE = '/home/user/data/accel/par'


def load_encoder(m):
    """Only one model's encoder in memory (this machine is shared and small)."""
    from hush.ensemble import SECOND_MODEL, load_second_model
    from hush.recognizer import Recognizer
    rec = Recognizer(beam=20)
    if m == 0:
        enc = rec.model.encoder
    else:
        enc = load_second_model(SECOND_MODEL, len(rec.token_list), rec.train_args).encoder
    del rec
    return enc.eval()


def stage_enc(a):
    """Encoder outputs of one model for every variant, saved as CACHE/<variant>_<model>_<clip>.npy."""
    from eval import usr_clips
    from hush import accel
    from hush.recognizer import Recognizer
    os.makedirs(CACHE, exist_ok=True)
    enc = load_encoder(a.model)
    accel.build([enc], onnx=True, coreml=True)
    clips = usr_clips.load('A')[:a.n]
    for variant in a.variants.split(','):
        fn = None
        for i, (video, label) in enumerate(clips):
            out = f'{CACHE}/{variant}_{a.model}_{i}.npy'
            if os.path.exists(out) or (variant in ('coreml', 'half') and i >= a.k):
                continue
            x = Recognizer.normalize(video)[0]
            L = accel.bucket_for(len(x))
            if L is None:
                continue
            if fn is None:  # load what the variant needs only when there is work
                if variant == 'torch':
                    fn = lambda x, L: accel.reference(enc, x)
                elif variant == 'buckets':
                    fn = lambda x, L, b=accel.TorchBucketed(enc): b(x)
                elif variant == 'onnx':
                    fn = lambda x, L, b=accel.OnnxBackend(enc, 'cpu', threads=a.threads): b(x)
                elif variant == 'coreml':
                    from eval import accel_mil
                    prog = accel_mil.load_program(os.path.join(accel.model_dir(enc), 'encoder_fp16.mlpackage'))
                    def fn(x, L):
                        xp, mask = accel.pad_clip(x, L)
                        return accel_mil.run(prog, f'L{L}', {'x': xp, 'mask': mask})['enc'][:len(x)]
                elif variant == 'half':
                    hm = accel.MaskedEncoder(copy.deepcopy(enc).half()).eval()
                    def fn(x, L):
                        xp, mask = accel.pad_clip(x, L)
                        return hm(xp.half(), mask.half())[:len(x)].float()
            with torch.no_grad():
                t = time.time(); o = fn(x, L); dt = time.time() - t
            np.save(out + '.tmp.npy', o.numpy().astype(np.float32)); os.replace(out + '.tmp.npy', out)
            with open(f'{CACHE}/times.jsonl', 'a') as f:
                f.write(json.dumps(dict(variant=variant, model=a.model, i=i, frames=len(x), s=dt, threads=a.threads)) + '\n')
            print(variant, a.model, i, len(x), f'{dt:.2f}s', flush=True)
        fn = None


def stage_decode(a):
    from eval import usr_clips
    from hush import accel
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    done = {}
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line); done[r['i']] = r
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True)
    for m in rec.models():
        m.encoder = None  # the encoder outputs come from disk
    clips = usr_clips.load('A')[:a.n]
    for i, (video, label) in enumerate(clips):
        have = {v: [f'{CACHE}/{v}_{m}_{i}.npy' for m in (0, 1)] for v in ('torch', 'buckets', 'onnx', 'coreml', 'half')}
        have = {v: p for v, p in have.items() if all(os.path.exists(q) for q in p)}
        if 'torch' not in have or (i in done and set(done[i]['wrong']) == set(have)):
            continue
        ref = [torch.from_numpy(np.load(q)) for q in have['torch']]
        row = dict(i=i, frames=len(ref[0]), err={}, words=0, wrong={}, changed=[])      # no sentences: the test texts are licensed
        text = {}
        for v, p in have.items():
            e = [torch.from_numpy(np.load(q)) for q in p]
            if v != 'torch':
                row['err'][v] = max(accel.rel_error(o, r) for o, r in zip(e, ref))
            with torch.no_grad():
                text[v] = rec.decode(tuple(e))[0]['text']
            row['wrong'][v], row['words'] = edits(label, text[v])
            if text[v] != text['torch']: row['changed'].append(v)
        with open(OUT, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(i, row['frames'], {k: f'{v:.1e}' for k, v in row['err'].items()},
              row['changed'], flush=True)


def summary(a):
    done = {}
    for line in open(OUT):
        r = json.loads(line); done[r['i']] = r
    rows = [done[i] for i in sorted(done)]
    lines = [f'[parity] {time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())} LRS3-test split A, {len(rows)} clips, two models, beam 20, 8-bit decoders; '
             f'encoder output vs plain PyTorch (largest per-frame relative error over both models) and sentences whose first choice changed:']
    for k in ('buckets', 'onnx', 'coreml', 'half'):
        rs = [r for r in rows if k in r['err']]
        if not rs:
            continue
        e = [r['err'][k] for r in rs]
        ch = sum(k in r['changed'] for r in rs)
        w0 = [(r['wrong']['torch'], r['words']) for r in rs]; w1 = [(r['wrong'][k], r['words']) for r in rs]
        lines.append(f'  {k:<8} n={len(rs):<3} rel. error median {np.median(e):.1e} max {max(e):.1e}; changed sentences {ch}/{len(rs)}; '
                     f'words wrong {sum(x for x, _ in w1) / sum(n for _, n in w1):.4f} (PyTorch on the same clips {sum(x for x, _ in w0) / sum(n for _, n in w0):.4f})')
    ts = [json.loads(l) for l in open(f'{CACHE}/times.jsonl')] if os.path.exists(f'{CACHE}/times.jsonl') else []
    for v in ('torch', 'buckets', 'onnx'):
        t = [r for r in ts if r['variant'] == v]
        if t:
            lines.append(f'  time, one encoder, {t[0]["threads"]} threads on the shared (overloaded) CPU: {v:<8} {np.mean([r["s"] for r in t]):.2f}s per clip '
                         f'(mean {np.mean([r["frames"] for r in t]) / 25:.1f}s of video, n={len(t)})')
    print('\n'.join(lines))
    with open(LOG, 'a') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['enc', 'decode', 'summary'])
    ap.add_argument('--model', type=int, default=0); ap.add_argument('--variants', default='torch,buckets,onnx,coreml,half')
    ap.add_argument('--n', type=int, default=40); ap.add_argument('--k', type=int, default=12)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    logging.disable(logging.WARNING)
    dict(enc=stage_enc, decode=stage_decode, summary=summary)[a.stage](a)


if __name__ == '__main__':
    main()
