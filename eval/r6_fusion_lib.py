"""Shared code of the fusion experiment (docs/research/r6_fusion.md): a beam search equal to the app's (two models voting,
8-bit, beam 20) in which every prefix's lip-model scores are kept, so that many language-model settings can be tried on a
clip for the price of one decode. The lip models read cached encoder outputs; prefixes are kept on disk per clip."""
import os, sys, json, time, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

R = '/home/user/data/r6/fusion'
CTX = '/home/user/data/cursorctx/contexts.json'
KEYS = ('decoder', 'decoder2', 'lm', 'ctc', 'ctc2')
AM = np.array([0.45, 0.45, 0.0, 0.05, 0.05], np.float32)
TOP, Q, NEVER = 40, 128.0, -32768      # pieces kept per prefix; scores in 1/128 steps; "impossible" for CTC
NEUTRAL = ("I think that is the main point. We talked about it for a while, and then we moved on. There are a few more things "
           "we have to do. It was a good day, and I'm glad you could be here.")
SPLIT_IDS = {'A': list(range(200)), 'B': list(range(300, 500)), 'C': list(range(200, 300)) + list(range(500, 661))}
SPLIT_IDS.update({k.lower(): v for k, v in SPLIT_IDS.items()})       # a, b, c: the same clips, first search with the built-in language model at 0.15 (the app's weight since)


def encodings(split):
    """clip -> (encoder output 1, encoder output 2), memory-mapped."""
    f = {'A': '/home/user/data/enc2_cache_0_200.pt', 'B': '/home/user/data/enc2_cache_300_200.pt', 'C': '/home/user/data/plm/enc2_C.pt'}[split.upper()]
    c = torch.load(f, mmap=True)
    return {i: (c['e1'][k], c['e2'][k]) for k, i in enumerate(SPLIT_IDS[split])}


class Acoustics:
    """prefix (tuple of piece ids) -> (ids, scores[5, n]) of its TOP best next pieces under decoder x2 + language model, and <eos>."""
    def __init__(self, load_rec, enc, path):
        self.load_rec, self.enc, self.path = load_rec, enc, path
        self.mem, self.st, self.new, self.sec, self.miss = {}, {}, 0, 0.0, 0
        self.ctc = None
        if os.path.exists(path):
            z = np.load(path)
            ofs = 0; keys = z['keys']; lens = z['lens']; k = 0
            for j, n in enumerate(lens.tolist()):
                p = tuple(keys[k:k + n].tolist()); k += n
                m = int(z['m'][j]); self.mem[p] = (z['ids'][ofs:ofs + m], z['v'][:, ofs:ofs + m]); ofs += m

    def save(self):
        if not self.new: return
        ks = list(self.mem)
        np.savez_compressed(f'{self.path}.{os.getpid()}.npz', keys=np.array([t for p in ks for t in p], np.int16), lens=np.array([len(p) for p in ks], np.int16),
                            m=np.array([len(self.mem[p][0]) for p in ks], np.int16), ids=np.concatenate([self.mem[p][0] for p in ks]),
                            v=np.concatenate([self.mem[p][1] for p in ks], 1))
        os.replace(f'{self.path}.{os.getpid()}.npz', self.path); self.new = 0

    def get(self, prefixes):
        todo = [p for p in prefixes if p not in self.mem]
        if todo: self._score(todo)
        return [(self.mem[p][0], self._float(self.mem[p][1])) for p in prefixes]

    @staticmethod
    def _float(v):
        x = v.astype(np.float32) / Q; x[v == NEVER] = -1e10; return x

    @torch.no_grad()
    def _score(self, todo):
        t0 = time.time(); self.miss += len(todo)
        rec = self.load_rec(); eos = len(rec.token_list) - 1; e1, e2 = self.enc
        if self.ctc is None:
            self.logp = [m.ctc.log_softmax(e.unsqueeze(0))[0].numpy() for m, e in ((rec.model, e1), (rec.model2, e2))]
            self.ctc = [{}, {}]
        ys = torch.tensor([(eos,) + p for p in todo]); n = len(todo)
        parents = [p[:-1] for p in todo]
        inc = len(todo[0]) and all(p in self.st for p in parents)
        out = []
        for k, (s, e) in enumerate(((rec.model.decoder, e1), (rec.model2.decoder, e2), (rec.beam_search.scorers['lm'], e1))):
            s = getattr(s, 'dec', s)
            sc, st = s.batch_score(ys, [self.st[p][k] for p in parents] if inc else [None] * n, e.unsqueeze(0).expand(n, *e.shape))
            out.append(sc.numpy())
            for p, x in zip(todo, st): self.st.setdefault(p, [None] * 3)[k] = x
        full = 0.45 * (out[0] + out[1]) + 0.3 * out[2]
        for j, p in enumerate(todo):
            ids = np.argpartition(-full[j], TOP)[:TOP]
            if eos not in ids: ids = np.append(ids, eos)
            ids = ids[np.argsort(-full[j][ids])]
            v = np.stack([o[j, ids] for o in out] + [self._ctc(m, p, ids, eos) for m in (0, 1)])
            q = np.clip(np.round(v * Q), -32767, 32767).astype(np.int16); q[v < -1e6] = NEVER
            self.mem[p] = (ids.astype(np.int16), q); self.new += 1
        self.sec += time.time() - t0

    def _state(self, m, p):
        """CTC forward variables (T, 2) of a prefix, and its prefix score."""
        s = self.ctc[m].get(p)
        if s is None:
            lp = self.logp[m]; T = len(lp)
            if not p:
                r = np.full((T, 2), -1e10); r[:, 1] = np.cumsum(lp[:, 0]); s = (r, 0.0)
            else:
                r, psi = self._extend(m, p[:-1], np.array([p[-1]])); s = (r[:, :, 0], float(psi[0]))
            self.ctc[m][p] = s
        return s

    def _extend(self, m, p, ids):
        lp = self.logp[m]; T = len(lp); r0, _ = self._state(m, p); L = len(p)
        x = lp[:, ids]; tot = np.logaddexp(r0[:, 0], r0[:, 1])
        phi = np.repeat(tot[:, None], len(ids), 1)
        if L: phi[:, ids == p[-1]] = r0[:, 1:2]
        r = np.full((T, 2, len(ids)), -1e10)
        if L == 0: r[0, 0] = x[0]
        b = lp[:, 0]; start = max(L, 1)
        for t in range(start, T):
            r[t, 0] = np.logaddexp(r[t - 1, 0], phi[t - 1]) + x[t]
            r[t, 1] = np.logaddexp(r[t - 1, 0], r[t - 1, 1]) + b[t]
        px = np.concatenate([phi[:1], phi[:-1]]) + x
        psi = np.logaddexp.reduce(np.concatenate([px[start:T], r[start - 1:start, 0]]), 0)
        return r, psi

    def _ctc(self, m, p, ids, eos):
        r0, s0 = self._state(m, p)
        _, psi = self._extend(m, p, ids)
        psi[ids == eos] = np.logaddexp(r0[-1, 0], r0[-1, 1]); psi[ids == 0] = -1e10
        out = psi - s0; out[psi < -1e9] = -1e10
        return out


def end_detect(ended, i, M=3):
    if not ended: return False
    best = max(h['score'] for h in ended); c = 0
    for m in range(M):
        same = [h['score'] for h in ended if h['len'] == i - m]
        if same and max(same) - best < -10: c += 1
    return c == M


def search(ac, tokens, T, lm=0.3, beam=20, pre=30, fuse=None):
    """The app's beam search. fuse: None, or a hush.fusion.Fusion-like object with start() -> state and
    step(states, base, cands) -> (llm totals of the candidates, function that gives a candidate's new state)."""
    eos = len(tokens) - 1; w = AM + np.array([0, 0, lm, 0, 0], np.float32)
    wf = w * np.array([1, 1, 1, 0, 0], np.float32)
    run = [dict(p=(), am=0.0, v=np.zeros(5), st=fuse.start() if fuse else None, f=0.0)]; ended = []
    for i in range(T):
        S = ac.get([h['p'] for h in run]); cand = []
        for k, (h, (ids, v)) in enumerate(zip(run, S)):
            full = wf @ v; keep = np.argsort(-full, kind='stable')[:pre]
            e = int(np.flatnonzero(ids == eos)[0])
            if e not in keep: keep = np.append(keep, e)
            sc = h['am'] + w @ v[:, keep]
            cand += [(float(s) + h['f'], float(s), k, int(ids[j]), int(j)) for s, j in zip(sc, keep) if s > -1e8]
        cand.sort(key=lambda c: -c[0])
        if fuse:
            cand = cand[:fuse.K]
            tot, new = fuse.step([h['st'] for h in run], [(c[2], c[3], c[1]) for c in cand])
            order = sorted(range(len(cand)), key=lambda j: -(cand[j][1] + tot[j]))[:beam]
        else:
            order = range(min(beam, len(cand)))
        nxt = []
        for j in order:
            _, am, k, tok, col = cand[j]; h = run[k]
            x = dict(p=h['p'] + (tok,), am=am, v=h['v'] + S[k][1][:, col], st=new(j) if fuse else None, f=tot[j] if fuse else 0.0)
            if tok == eos or i == T - 1:
                x['len'] = len(x['p']) + 1 + (tok != eos); x['score'] = x['am'] + x['f']; ended.append(x)
            else: nxt.append(x)
        run = nxt
        if not run or end_detect(ended, i): break
    ended.sort(key=lambda h: -h['score'])
    return ended


def text_of(p, tokens):
    return ''.join(tokens[t] for t in p if tokens[t] not in ('<eos>', '<blank>')).replace('▁', ' ').strip()


def load_recognizer():
    from eval.mbr_lib import load_decoders
    rec, _ = load_decoders(20)
    return rec


def shard(ids):
    """SHARD=k/n in the environment: this process does every n-th clip."""
    k, n = map(int, os.environ.get('SHARD', '0/1').split('/')); return ids[k::n]


def append(path, row):
    """One line in one write, so that several processes can share a file."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644); os.write(fd, (json.dumps(row) + '\n').encode()); os.close(fd)


def token_list():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return ['<blank>'] + [w.split()[0] for w in open(os.path.join(root, 'pipelines', 'tokens', 'unigram5000_units.txt')).read().splitlines()] + ['<eos>']
