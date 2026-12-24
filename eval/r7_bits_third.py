"""BRAVEn and ViSpeR for the bits measure (docs/research/r7_bits.md): two more ways of training, neither part of Hush.

  python eval/r7_bits_third.py check braven|visper LISTS.json            # the fast table against scoring each word by itself
  python eval/r7_bits_third.py read braven|visper LISTS.json DIR [--jobs 4]      # as eval/r7_bits.py read"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from eval import r7_bits_lib as lib


class ThirdReader(lib.Reader):
    """Their attention decoder; lead: what the decoder is fed between the start and the text (ViSpeR: the mark for English)."""
    def __init__(self, name):
        from eval import third_lib
        from hush.beam import DecoderNet
        self.t = third_lib.load(name); self.m = self.t.model; symbols = list(self.t.tok.TOKENS if name == 'braven' else self.t.tokens); self.size = len(symbols)
        self.finish(symbols, self.t.eos); self.lead = list(self.t.prefix); self.m.decoder.embed[1].extend_pe(torch.zeros(1, 1000, 1)); self.net = DecoderNet(self.m.decoder)      # the table of places is not in their files

    def ids(self, text): return self.t.encode_text(text)
    def pieces(self, word): return super().pieces('TO MORROW' if word.upper() == 'TOMORROW' else word.upper())
    def encode(self, crops): return self.t.encode(crops)[None]

    def logp(self, mem, rows, lm=False):
        n = len(self.lead); L = max(map(len, rows)) + 1 + n; x = torch.tensor([[self.end] + self.lead + r + [self.end] * (L - 1 - n - len(r)) for r in rows])
        return self.m.decoder(x, self.t.subsequent_mask(L).unsqueeze(0), mem.expand(len(x), -1, -1), None)[0][:, n:].log_softmax(-1)

    def ctc(self, mem): return self.m.ctc.log_softmax(mem)[0]


def reader(name):
    rd = ThirdReader(name)
    if rd.lead:      # the shared table knows no lead: here it is a first word that is given and never asked for
        plain = lib.words_table
        def table(r, mem, W, lists):
            if not getattr(r, 'lead', None): return plain(r, mem, W, lists)
            return plain(r, mem, [r.lead] + W, [[]] + lists)[1:]
        lib.words_table = table
    return rd


def check(name, lists):
    """Largest difference between the two ways, over a few places of three clips; and the time of one table."""
    import json, time
    from eval.openbench import load
    rd = reader(name); C = load('dev')[:3]; P = json.load(open(lists)); worst = 0
    with torch.no_grad():
        for c in C:
            t = time.time(); mem = rd.encode(c['crops']); t1 = time.time() - t; W = [rd.pieces(w) for w in c['text'].split()]; before = [[t for w in W[:n] for t in w] for n in range(len(W))]
            L = [[rd.pieces(w) for w in p['words'][:12]] + [W[n], [rd.end]] for n, p in enumerate(P[c['id']]['places'])]; t = time.time(); a = lib.words_table(rd, mem, W, L); t2 = time.time() - t
            for n in (0, len(W) // 2, len(W) - 1): worst = max(worst, float(np.abs(a[n] - lib.words_after(rd, mem, [before[n]] * len(L[n]), L[n]).numpy()).max()))
            h = lib.first_choice(rd, [mem], before); print(f'encode {t1:.1f} s, table of {sum(map(len, L))} words {t2:.1f} s; first choice right at {sum(x == w for x, w in zip(h, W))} of {len(W)}')
    print('largest difference in log probability:', round(worst, 5))


if __name__ == '__main__':
    a = sys.argv[1:]; n = int(a.pop(a.index('--jobs') + 1)) if '--jobs' in a else 4; a = [x for x in a if x != '--jobs']; torch.set_num_threads(1)
    if a[0] == 'check': check(a[1], a[2])
    else:
        from eval.r7_bits import read
        sys.exit(0 if read(a[1], a[2], a[3], n, rd=reader(a[1])) else 1)
