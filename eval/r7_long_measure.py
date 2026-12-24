"""Per word and per picture measures for docs/research/r7_long.md. Needs main's code, the fetched dev clips (eval/openbench.py fetch) and {id: {ref, hyp}} files of eval/r7_signal_devread.py.
  python eval/r7_long_measure.py frames|sound|whisper|surprise [--procs 4]      # writes into LONG (texts inside: stays outside git); resumable"""
import json, math, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
LONG = os.environ.get('LONG', '/home/user/data/r7sig/long'); FILES = os.environ.get('READ', '/home/user/data/r7sig/devfiles')


def refs(): return {i: r['ref'] for i, r in json.load(open(FILES + '/vote.json')).items()}


def audio(i):
    from eval.openbench import DATA
    return np.frombuffer(subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', f'{DATA}/clips/{i}.mp4', '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16).astype(np.float32) / 32768


def fork(n, work):
    P = []
    for j in range(n):
        p = os.fork()
        if p: P.append(p); continue
        code = 1
        try: work(j); code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    return [os.waitpid(p, 0)[1] for p in P]


def frames(ids, procs):
    from eval.openbench import DATA, as_camera
    def work(j):
        import cv2
        from hush import quality
        from hush.landmarks import FaceLandmarks68
        from hush.roi import resample_to_25fps
        cv2.setNumThreads(1); yy, xx = np.mgrid[-32:32, -32:32]; rad = np.hypot(yy, xx); han = np.hanning(64)[:, None] * np.hanning(64)[None]
        for i in ids[j::procs]:
            out = f'{LONG}/frames_{i}.npz'
            if os.path.exists(out): continue
            v = cv2.VideoCapture(f'{DATA}/clips/{i}.mp4'); fps = v.get(cv2.CAP_PROP_FPS); fr = []
            while (r := v.read())[0]: fr.append(r[1])
            fr, fps = as_camera(fr, fps); fl = FaceLandmarks68(video_mode=True); L = [fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), k / fps * 1000)[0] for k, f in enumerate(fr)]; fl.close()
            c = np.load(f'{DATA}/clips/{i}.npy').astype(np.float32); sel = resample_to_25fps(np.arange(len(fr)) / fps)[:len(c)]; g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fr]
            same = np.r_[False, [np.abs(cv2.resize(a, (160, 90)).astype(int) - cv2.resize(b, (160, 90))).mean() < .15 for a, b in zip(g, g[1:])]]; R = []
            for n, k in enumerate(sel):
                l = L[k]; q = c[n]; s = np.sqrt(np.abs(np.fft.fftshift(np.fft.fft2((q[16:80, 16:80] - q[16:80, 16:80].mean()) * han))) ** 2)
                w = np.linalg.norm(l[54] - l[48]) if l is not None else np.nan; shift = np.hypot(*cv2.phaseCorrelate(c[n - 1], q)[0]) if n else 0.
                R.append([w, abs(quality.yaw(l)) if l is not None else np.nan, np.linalg.norm(l[66] - l[62]) / w if l is not None else np.nan, w / np.linalg.norm(l[36:42].mean(0) - l[42:48].mean(0)) if l is not None else np.nan,
                          s[(rad > 16) & (rad <= 32)].sum() / s[(rad > 1) & (rad <= 32)].sum(), q[24:72, 16:80].mean(), shift, float(same[k]), float(l is None)])
            np.savez(out, m=np.array(R, np.float32))      # 25 a second: mouth width px, turn, opening, width in eye distances, sharpness, light, jump, repeated, no face
    print('failed:', fork(procs, work))


def ctc_align(lp, ids, blank):
    from eval.r7_signal_clock import align
    if blank: lp = lp.copy(); lp[:, [0, blank]] = lp[:, [blank, 0]]
    return align(lp, ids)


def sound(ids, procs):
    """wav2vec2: when each true word is said, how well the sound fits it, and what the recognizer writes by itself."""
    import torch
    from transformers import AutoProcessor, AutoModelForCTC
    n = 'facebook/wav2vec2-large-960h-lv60-self'; P = AutoProcessor.from_pretrained(n); m = AutoModelForCTC.from_pretrained(n).eval(); V = P.tokenizer.get_vocab(); T = refs(); torch.set_num_threads(1)
    def work(j):
        for i in ids[j::procs]:
            out = f'{LONG}/sound_{i}.json'
            if os.path.exists(out): continue
            x = np.pad(audio(i), 4000)
            with torch.no_grad(): lp = m(P(x, sampling_rate=16000, return_tensors='pt').input_values).logits.log_softmax(-1)[0].numpy()
            w = T[i].split(); s = '|'.join(w); tok = [V[c] for c in s if c in V]; a = ctc_align(lp, tok, V['<pad>']); W, k = [], 0
            for x_ in w: z = [c for c in x_ if c in V]; W.append((a[k] * .02 - .25, a[k + len(z) - 1] * .02 - .23)); k += len(z) + 1
            json.dump(dict(words=W, heard=P.decode(lp.argmax(-1)), seconds=len(x) / 16000 - .5), open(out, 'w'))
    print('failed:', fork(procs, work))


def whisper(ids, procs):
    from faster_whisper import WhisperModel
    m = WhisperModel('deepdml/faster-whisper-large-v3-turbo-ct2', device='cpu', compute_type='int8', cpu_threads=procs)
    for i in ids:
        out = f'{LONG}/whisper_{i}.json'
        if not os.path.exists(out): json.dump(' '.join(s.text for s in m.transcribe(np.pad(audio(i), 8000), language='en', beam_size=5, condition_on_previous_text=False)[0]), open(out, 'w'))


def surprise(ids, procs):
    """bits per true word for Qwen2.5-0.5B, given the true words of the clip before it; the written form (capitals, points) as text"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval.openbench import meta
    n = 'Qwen/Qwen2.5-0.5B'; tok = AutoTokenizer.from_pretrained(n); m = AutoModelForCausalLM.from_pretrained(n, torch_dtype=torch.float32).eval(); T = refs(); M = {c['id']: c for c in meta('dev')}; out = {}
    for i in ids:
        w = T[i].lower().split(); e = tok(' ' + ' '.join(w), return_offsets_mapping=True); ids_ = [tok.eos_token_id] + e['input_ids']
        with torch.no_grad(): lp = m(torch.tensor([ids_])).logits.log_softmax(-1)[0]
        b = [-float(lp[k, t]) / math.log(2) for k, t in enumerate(e['input_ids'])]; ends = np.cumsum([len(x) + 1 for x in w]); bits = np.zeros(len(w))
        for v, (s, z) in zip(b, e['offset_mapping']): bits[min(len(w) - 1, int(np.searchsorted(ends, z)))] += v
        out[i] = bits.tolist()
    json.dump(out, open(LONG + '/surprise.json', 'w'))


if __name__ == '__main__':
    n = int(sys.argv[sys.argv.index('--procs') + 1]) if '--procs' in sys.argv else 4; os.makedirs(LONG, exist_ok=True); dict(frames=frames, sound=sound, whisper=whisper, surprise=surprise)[sys.argv[1]](sorted(refs()), n)
