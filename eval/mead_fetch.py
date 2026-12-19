"""Get the MEAD proxy used by eval/adapt_many.py: many clips of one speaker reading varied sentences.

MEAD (Wang et al., ECCV 2020) is released by its authors for research use. We read single clips out of a Hugging Face
mirror of its front-camera videos (NoahMartinezXiang/2020_MEAD, MEAD.zip, 14 GB) with HTTP range requests, so only
the chosen actors are downloaded (about 1 GB each). Nothing from it is stored in this repository.

  python eval/mead_fetch.py fetch M007                       # -> /home/user/data/mead/M007/*.mp4
  uv run --with faster-whisper python eval/mead_fetch.py transcribe M007   # -> /home/user/data/mead/M007.json
  python eval/mead_fetch.py crop M007                        # the clips adapt_many.py uses -> mead_crops/M007/*.npy

MEAD ships no per-clip text, so Whisper (small.en) transcribes one clip of each (emotion, sentence number) per actor,
about 250 per actor, at a random intensity. eval/adapt_many.py groups the transcripts of the same sentence across
actors and uses the most typical one as the reference. (Our run used medium.en for the first ~100 clips of two actors.)
"""
import sys, os, re, io, glob, json, zlib, struct, zipfile, subprocess, argparse
import concurrent.futures as cf
import numpy as np

URL = 'https://huggingface.co/datasets/NoahMartinezXiang/2020_MEAD/resolve/main/MEAD.zip'
DATA = '/home/user/data/mead'


class RangeFile(io.RawIOBase):
    """Read-only file over HTTP range requests (enough for zipfile to read the central directory)."""
    def __init__(self, url):
        import requests
        self.s = requests.Session()
        r = self.s.get(url, headers={'Range': 'bytes=0-0'})
        self.url, self.size, self.pos = r.url, int(r.headers['Content-Range'].split('/')[1]), 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def get(self, start, n):
        r = self.s.get(self.url, headers={'Range': f'bytes={start}-{start + n - 1}'}); r.raise_for_status()
        return r.content

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        d = self.get(self.pos, n); b[:len(d)] = d; self.pos += len(d)
        return len(d)


def fetch(actor):
    f = RangeFile(URL)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    infos = [i for i in z.infolist() if i.filename.endswith('.mp4') and f'/{actor}_' in i.filename]
    out = f'{DATA}/{actor}'; os.makedirs(out, exist_ok=True)
    print(len(infos), 'clips', round(sum(i.compress_size for i in infos) / 1e9, 2), 'GB', flush=True)

    def get(i):
        dst = os.path.join(out, os.path.basename(i.filename))
        if os.path.exists(dst) and os.path.getsize(dst) == i.file_size:
            return
        h = f.get(i.header_offset, 30); n, m = struct.unpack('<HH', h[26:30])
        d = f.get(i.header_offset + 30 + n + m, i.compress_size)
        if i.compress_type == zipfile.ZIP_DEFLATED:
            d = zlib.decompress(d, -15)
        assert len(d) == i.file_size and zlib.crc32(d) == i.CRC, i.filename
        open(dst + '.part', 'wb').write(d); os.replace(dst + '.part', dst)

    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(get, infos))


def transcribe(actor, threads=2, model='small.en'):
    import random
    from faster_whisper import WhisperModel
    out = f'{DATA}/{actor}.json'
    res = json.load(open(out)) if os.path.exists(out) else {}
    by = {}
    for f in sorted(glob.glob(f'{DATA}/{actor}/*.mp4')):
        m = re.match(r'[MW]\d+_(\w+?)_level_\d_.*_(\d+)\.mp4', os.path.basename(f))
        by.setdefault(m.groups(), []).append(f)
    random.seed(0)
    files = [random.choice(v) for _, v in sorted(by.items())]
    m = WhisperModel(model, device='cpu', compute_type='int8', cpu_threads=threads)
    for i, f in enumerate(files):
        k = os.path.basename(f)
        if k in res:
            continue
        b = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', f, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'],
                           capture_output=True, check=True).stdout
        segs, _ = m.transcribe(np.frombuffer(b, np.int16).astype(np.float32) / 32768.0, language='en', beam_size=5,
                               condition_on_previous_text=False)
        res[k] = ' '.join(s.text.strip() for s in segs).strip()
        if i % 20 == 0:  # resumable
            json.dump(res, open(out + '.tmp', 'w'), indent=0); os.replace(out + '.tmp', out)
    json.dump(res, open(out + '.tmp', 'w'), indent=0); os.replace(out + '.tmp', out)


def crop(actor, n_train=150):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import cv2
    from eval.e2e_cremad import HushPipeline
    from eval.adapt_many import split, CROPS
    tr, te, _ = split(actor, n_train)
    dst = f'{CROPS}/{actor}'; os.makedirs(dst, exist_ok=True)
    hp = HushPipeline()
    for k in te + tr:
        p = f'{dst}/{k}.npy'
        if os.path.exists(p) or os.path.exists(p + '.none'):
            continue
        cap = cv2.VideoCapture(f'{DATA}/{actor}/{k}.mp4'); fps = cap.get(cv2.CAP_PROP_FPS); fr = []
        while True:  # resized to the app's 1280x720 as frames are read
            ok, f = cap.read()
            if not ok:
                break
            fr.append(cv2.resize(f, (round(f.shape[1] * 720 / f.shape[0]), 720), interpolation=cv2.INTER_AREA))
        c = hp.crops(fr, fps)
        if c is None:
            open(p + '.none', 'w').close()
        else:
            np.save(p, c)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step', choices=['fetch', 'transcribe', 'crop']); ap.add_argument('actor')
    a = ap.parse_args()
    {'fetch': fetch, 'transcribe': transcribe, 'crop': crop}[a.step](a.actor)
