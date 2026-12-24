"""Fetch FLARE Large's weights from the authors' own page (huggingface.co/Anony94/FLARE-checkpoints, a pinned version).

  python -m hush.flare_get                 # what the app does on first use of --flare: 1.7 GB of download, 0.8 GB kept
  python -m hush.flare_get base large --to DIR

The authors' files hold optimizer state too (2.1 and 4.8 GB). A PyTorch file is an uncompressed zip, so only the model's own
tensors are read, with range requests, into a file with holes; every piece is checked against the zip's CRC-32, and the
result, stored in 16 bits (base 0.33 GB, large 0.77 GB), against a fingerprint of the tensors recorded here. Nothing
pickled is executed (hush.flare.convert). Licence questions: docs/research/r6_flare.md.
"""
import binascii, hashlib, io, os, pickletools, shutil, sys, time, urllib.request, zipfile
import torch

HOME = os.path.expanduser('~/.hush/flare')
REV = '4274a85d71186eda7ac425e13e0de27596b3265a'
URL = f'https://huggingface.co/Anony94/FLARE-checkpoints/resolve/{REV}/%s/finetuned/checkpoints/checkpoint_last.pt'
FILES = dict(base='exp_22_base', large='exp_22_2_large')
FINGERPRINT = dict(base='5dbbcea4fa4642624ce18f9759acbcf5b15b9d7a042ff629738a56af19505cfc', large='0317b8170866b25ec0e2b5d9151924324fd53a85556fde6137f87534c00d8c7f')
NEEDS = dict(base=1.1e9, large=2.6e9)      # free disk while it works: the 32-bit tensors, then the 16-bit file beside them


def fingerprint(path):
    """SHA-256 over names, shapes and numbers of the tensors and the word pieces (not the file: torch versions write it differently)."""
    ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True); h = hashlib.sha256('\n'.join(ck['symbols']).encode())
    for k in sorted(ck['model']):
        v = ck['model'][k]; h.update(f'{k} {tuple(v.shape)} {v.dtype}'.encode()); h.update(v.contiguous().view(torch.uint8).numpy() if v.dim() else v.numpy().tobytes())
    return h.hexdigest()


class Holes(io.RawIOBase):
    """A remote file whose bytes are fetched on first use and kept in a local file with holes."""
    def __init__(self, url, path):
        self.url, self.pos = url, 0
        self.size = int(self.request(0, 1)[1].split('/')[1])
        self.f = open(path, 'w+b'); self.f.truncate(self.size)

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos

    def request(self, a, b):
        with urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': f'bytes={a}-{b - 1}'}), timeout=120) as r:
            return r.read(), r.headers['Content-Range']

    def fetch(self, a, b):
        for k in range(5):
            try:
                d = self.request(a, b)[0]
                if len(d) == b - a: break
            except Exception:
                if k == 4: raise
            time.sleep(2 ** k)
        else: raise OSError('the download stopped short; run the same line again')
        self.f.seek(a); self.f.write(d)
        return d

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n > 0:
            buf[:n] = self.fetch(self.pos, self.pos + n); self.pos += n
        return max(n, 0)


def get(size='large', folder=HOME, say=lambda s: print(s, end='', flush=True)):
    """-> the path of the converted weights; downloads them the first time. Raises with a plain reason if it cannot."""
    dst = f'{folder}/{size}/flare.pt'
    if os.path.exists(dst): return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True); free = shutil.disk_usage(os.path.dirname(dst)).free
    if free < NEEDS[size]: raise OSError(f'needs {NEEDS[size] / 1e9:.1f} GB of free disk for the download, there is {free / 1e9:.1f} GB')
    from hush.flare import convert
    tmp = dst + '.part'
    h = Holes(URL % FILES[size], tmp); z = zipfile.ZipFile(io.BufferedReader(h, 1 << 16))
    info = {i.filename: i for i in z.infolist()}; root = next(n for n in info if n.endswith('/data.pkl'))[:-8]
    need, stop = set(), False                          # storages named before the optimizer state begins
    for op, arg, _ in pickletools.genops(z.read(root + 'data.pkl')):
        if arg == 'last_optimizer_state': break
        if isinstance(arg, str) and arg.isdigit(): need.add(f'{root}data/{arg}')
    small = {n for n in info if info[n].file_size < 1 << 16}
    todo = sorted((info[n] for n in (need | small) & info.keys()), key=lambda i: i.header_offset); got = 0
    while todo:                                        # neighbours in one request, up to 32 MB
        run = [todo.pop(0)]
        while todo and todo[0].header_offset - run[-1].header_offset - run[-1].file_size < 1 << 16 and todo[0].header_offset - run[0].header_offset < 1 << 25: run.append(todo.pop(0))
        a = run[0].header_offset; b = min(h.size, run[-1].header_offset + run[-1].file_size + 4096); d = h.fetch(a, b); got += len(d)
        for i in run:
            o = i.header_offset - a; o += 30 + int.from_bytes(d[o + 26:o + 28], 'little') + int.from_bytes(d[o + 28:o + 30], 'little')
            assert binascii.crc32(d[o:o + i.file_size]) == i.CRC, f'{i.filename} arrived damaged'
        say(f'\r  FLARE {size}: {got / 1e6:.0f} MB ')
    h.f.close(); convert(tmp, dst + '.new', torch.float16); os.remove(tmp)
    if fingerprint(dst + '.new') != FINGERPRINT[size]:
        os.remove(dst + '.new'); raise ValueError('the weights are not the ones this version was tested with; removed')
    os.replace(dst + '.new', dst); say(f'-> {dst}, {os.path.getsize(dst) / 1e6:.0f} MB\n')
    return dst


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sizes', nargs='*', metavar='SIZE', help='large (default) or base'); ap.add_argument('--to', default=HOME); a = ap.parse_args()
    for x in a.sizes or ['large']: get(x, a.to)
