"""Seen or guessed, on running speech (docs/research/r7_bits.md, part A).

  FLARE=flare.pt python eval/r7_bits.py read main|second|flare OUT.jsonl [--jobs 4] [--first N]
  python eval/r7_bits.py report MAIN.jsonl SECOND.jsonl FLARE.jsonl
OUT holds words, so it stays outside git; report prints counts and rates only."""
import argparse, json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
K = 16


def others(clips, i):
    """The K clips of other people that are nearest in length (ties: order in the list)."""
    n = len(clips[i]['crops']); c = [j for j in range(len(clips)) if clips[j]['speaker'] != clips[i]['speaker']]
    return sorted(c, key=lambda j: (abs(len(clips[j]['crops']) - n), j))[:K]


def one(rd, clips, i, enc):
    import torch
    from eval.r7_bits_lib import words_after, first_choice, ctc_prefix
    c = clips[i]; x = c['crops']; words = c['text'].split(); W = rd.split(' '.join(words))
    said = [rd.word(w) for w in W]; before = [[t for w in W[:n] for t in w] for n in range(len(W))]
    own = enc(i); mix = [enc(j) for j in others(clips, i)]
    still, blank = rd.encode(np.repeat(x[len(x) // 2][None], len(x), 0)), rd.encode(np.full_like(x, round(0.421 * 255)))
    ways = dict(video=[own], foreign=mix[:1], still=[still], blank=[blank], mixture=mix)
    def weights(ps): return torch.cat([torch.zeros(1, ps.shape[1]).double(), ps.cumsum(0)[:-1]])      # how well each clip explained the words before
    P = {k: torch.stack([words_after(rd, m, before, W) for m in v], 1) for k, v in ways.items()}
    logw = {k: weights(p) for k, p in P.items()}
    over = lambda p, w: (p + w.log_softmax(1)).logsumexp(1)
    h = {k: first_choice(rd, v, before, logw[k]) for k, v in ways.items()}; H = h['video']
    out = dict(id=c['id'], speaker=c['speaker'], kind=c['kind'], frames=len(x), words=said, first={k: [rd.word(w) for w in v] for k, v in h.items()},
               p={k: over(P[k], logw[k]).tolist() for k in ways},
               ph={k: over(torch.stack([words_after(rd, m, before, H) for m in v], 1), logw[k]).tolist() for k, v in ways.items()})
    if rd.lm is not None:
        out['p']['lm'] = words_after(rd, own, before, W, True).tolist(); out['first']['lm'] = [rd.word(w) for w in first_choice(rd, [own], before, lm=True)]
        ids = [t for w in W for t in w]; ends = np.cumsum([0] + [len(w) for w in W]); q = {k: np.stack([ctc_prefix(rd.ctc(m), ids)[ends] for m in v], 1) for k, v in ways.items()}
        q = {k: np.logaddexp.reduce(v, 1) for k, v in q.items()}; out['ctc'] = {k: np.diff(v).tolist() for k, v in q.items()}
    return out


def read(name, out, jobs, first):
    import torch
    from eval.openbench import load
    from eval.r7_bits_lib import reader
    torch.set_num_threads(1); clips = load('dev'); rd = reader(name); order = np.random.default_rng(0).permutation(len(clips))[:first or None]
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set(); todo = [int(i) for i in order if clips[i]['id'] not in done]; print(len(todo), 'to go', flush=True); pids = []
    for j in range(jobs):
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try:
            memo = {}; t0 = time.time()
            def enc(i):
                if i not in memo: memo[i] = rd.encode(clips[i]['crops'])
                return memo[i]
            with open(out, 'a') as f, torch.no_grad():
                for k, i in enumerate(todo[j::jobs], 1):
                    f.write(json.dumps(one(rd, clips, i, enc)) + '\n'); f.flush()
                    if j == 0 and k % 10 == 0: print(f'{k} of {len(todo[j::jobs])}, {(time.time() - t0) / k:.1f} s each', flush=True)
            code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    bad = sum(bool(os.waitpid(p, 0)[1]) for p in pids); print('BITSFAILED' if bad else 'BITSREAD', name, flush=True); return not bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['read', 'report']); ap.add_argument('files', nargs='+'); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--first', type=int, default=0); a = ap.parse_args()
    if a.what == 'read': sys.exit(0 if read(*a.files, a.jobs, a.first) else 1)
    from eval.r7_bits_report import report
    report(a.files)
