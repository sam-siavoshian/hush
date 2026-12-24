"""Shared code for the sentence-building experiments (eval/r6_lattice_*.py, docs/research/r6_lattice.md)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

OUT = '/home/user/data/r6/lattice'
MBR = '/home/user/data/mbr'
OFF = {'A': 0, 'B': 300}
_sp = None


def spm():
    global _sp
    if _sp is None:
        import sentencepiece
        from hush.bias import SPM
        _sp = sentencepiece.SentencePieceProcessor(model_file=SPM)
    return _sp


class Data:
    """One split: clips = [{i, ref, frames, hyps: the app's beam list best first (toks, text, beam score)}]; enc(i) both
    encoder outputs from the caches of earlier studies."""
    def __init__(self, split, enc=True):
        import torch
        self.split = split
        rows = [json.loads(l) for l in open(f'{MBR}/nbest_C.jsonl' if split == 'C' else f'{MBR}/nbest_{OFF[split]}_200.jsonl')]
        self.clips = []
        for r in sorted(rows, key=lambda r: r['i']):
            hs = sorted((h for h in r['hyps'] if 'fused' in h['rank']), key=lambda h: h['rank']['fused'])
            self.clips.append(dict(i=r['i'], ref=r['ref'], frames=r['frames'], sec=r['sec']['fused'],
                                   hyps=[dict(toks=h['toks'], text=h['text'], score=h['beam']['fused']) for h in hs]))
        self.where = {}
        if enc:
            if split == 'C':
                for p in range(3):
                    d = torch.load(f'{MBR}/enc_C_{p}.pt', mmap=True)
                    for k, i in enumerate(d['ids']): self.where[i] = (d, k)
            else:
                d = torch.load(f'/home/user/data/enc2_cache_{OFF[split]}_200.pt', mmap=True)
                for k in range(200): self.where[OFF[split] + k] = (d, k)
        units = [l.split()[0] for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pipelines/tokens/unigram5000_units.txt'))]
        self.ids = {u: i + 1 for i, u in enumerate(units)}

    def enc(self, i):
        d, k = self.where[i]
        return d['e1'][k].clone(), d['e2'][k].clone()

    def encode(self, text):
        return [self.ids.get(p, self.ids['<unk>']) for p in spm().encode(text, out_type=str)]


def scorer():
    from eval.mbr_lib import load_decoders
    from hush.rescore import SentenceScorer
    rec, _ = load_decoders(20)
    return SentenceScorer(rec)


def errs(a, b):
    from rapidfuzz.distance import Levenshtein
    a, b = (x.split() if isinstance(x, str) else x for x in (a, b))
    return Levenshtein.distance(a, b)
