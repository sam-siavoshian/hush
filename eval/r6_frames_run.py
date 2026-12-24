"""Decode sentences with combinations of 25 fps streams from the same ~60 fps recording.
  python eval/r6_frames_run.py --part dev --variants v:p0 v:p0+p.5 a:p0+p.5 ... [--procs 4]     (resumes per sentence)
v: every (model, stream) votes in one beam.   a: encoder outputs averaged after shifting to the first stream's times.
n: averaged without shifting.   g: ResNet features averaged after shifting, before the conformer.
i: the attention decoder looks at the encoder outputs of all streams side by side, CTC at the first stream's.   Results: /home/user/data/fps/hyp/<part>/<variant>.jsonl"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_frames_lib import *
import torch, multiprocessing as mp
G = {}


def phase(name): return float(name.split('/')[0].split(':')[-1][0 if ':' in name else 1:] or 0) if name[:3] != 'app' else 0.0


def align(e, ph):
    """rows at ticks k + ph (0 <= ph < 1, counted from the first stream) -> linear interpolation at ticks k"""
    assert 0 <= ph < 1
    if ph == 0: return e
    prev = torch.cat([e[:1], e[:-1]]); return ph * prev + (1 - ph) * e


def members(enc, c, var):
    kind, st = var.split(':', 1); st = st.split('+')
    if kind == 'v': return [(m, 1 / (2 * len(st))) for s in st for m in (0, 1)], [enc(c, s, m) for s in st for m in (0, 1)]
    if kind == 'g': return [(0, .5), (1, .5)], [enc.merged(c, st, m, lambda e, n: align(e, phase(n) - phase(st[0]))) for m in (0, 1)]
    if kind == 'i': return [(0, .5), (1, .5)], [(torch.stack([enc(c, s, m) for s in st], 1).flatten(0, 1), enc(c, st[0], m)) for m in (0, 1)]
    out = []
    for m in (0, 1):
        E = [enc(c, s, m) if kind == 'n' else align(enc(c, s, m), phase(s) - phase(st[0])) for s in st]; out.append(torch.stack(E).mean(0))
    return [(0, .5), (1, .5)], out


def one(job):
    var, c, key = job
    if 'enc' not in G: torch.set_num_threads(1); G['enc'] = Enc(G['rec']); G['v'] = {}
    t = time.time(); mem, es = members(G['enc'], c, var); k = tuple(mem); t1 = time.time()
    if k not in G['v']: G['v'][k] = Vote(G['rec'], mem)
    h = G['v'][k](es); h = [(join(t_), s) for t_, s in h]
    return var, dict(key=key, spk=c['spk'], ref=join(c['ref']), hyp=h[0][0], n=len(join(c['ref']).split()), err=words_err(join(c['ref']), h[0][0]), nbest=h, enc_s=round(t1 - t, 2), dec_s=round(time.time() - t1, 2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part', default='dev'); ap.add_argument('--variants', nargs='+'); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--n', type=int, default=0)
    a = ap.parse_args(); S = [json.loads(l) for l in open(f'{D}/meta/{a.part}.jsonl')]; S = S[:a.n] if a.n else S
    os.makedirs(f'{D}/hyp/{a.part}', exist_ok=True); jobs = []; f = {}
    for v in a.variants:
        p = f"{D}/hyp/{a.part}/{v.replace('/', '%')}.jsonl"; done = {json.loads(l)['key'] for l in open(p)} if os.path.exists(p) else set(); f[v] = open(p, 'a')
        jobs += [(v, c, f"{c['seg']}_{c['k0']}") for c in S if f"{c['seg']}_{c['k0']}" not in done]
    if jobs:
        torch.set_num_threads(1); G['rec'] = recognizer(); t = time.time()
        with mp.get_context('fork').Pool(a.procs) as p:
            for v, r in p.imap_unordered(one, jobs, chunksize=4): f[v].write(json.dumps(r) + '\n'); f[v].flush()
        print(len(jobs), 'decodes', round(time.time() - t), 's')
