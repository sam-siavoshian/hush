"""Seen or guessed, on running speech (docs/research/r7_bits.md, parts A and C).

  python eval/r7_bits_outside.py LISTS.json                                      # once: the common word lists
  FLARE=flare.pt python eval/r7_bits.py read main|second|flare LISTS.json DIR [--jobs 4] [--first N]
  FLARE=flare.pt python eval/r7_bits.py free main|second|flare LISTS.json DIR    # DIR/main.free.jsonl: the same system reading without the true words before
  python eval/r7_bits.py report LISTS.json DIR/main DIR/second DIR/flare         # part A
  python eval/r7_bits.py beyond LISTS.json DIR/main DIR/second DIR/flare         # part C: checks and bits beyond the outside model
  python eval/r7_bits.py decide LISTS.json DIR/main DIR/second DIR/flare         # part C: do bits predict what words wrong cannot?

  python eval/r7_bits.py sums LISTS.json DIR/main ...                            # DIR/main.sums.json: sums per clip, no texts; compare and decide take these files in place of folders
  python eval/r7_bits.py compare LISTS.json DIR/main other.sums.json             # every pair of systems

Another system: give read() a Reader (eval/r7_bits_lib.py) with encode, logp, ids, start, stop and end; without a fast network words_after() serves.
DIR holds what depends on the texts, so it stays outside git; the reports print counts and rates only."""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
SIDE, SIZE, BLUR = 8, 100, (1.5, 3.0, 6.0)      # clips from each kind of camera; words in a list; pixels
WAYS = ['video', 'foreign', 'still', 'blank'] + [f'blur {b:g}' for b in BLUR]


def others(clips, i):
    """8 clips from studio and 8 from webcams, of other people, nearest in length; and one more, from either kind in turn, to stand in for the video."""
    n = len(clips[i]['crops']); near = lambda web: sorted((j for j in range(len(clips)) if clips[j]['speaker'] != clips[i]['speaker'] and (clips[j]['kind'] == 'webcam') == web), key=lambda j: (abs(len(clips[j]['crops']) - n), j))
    s, w = near(False), near(True); return s[:SIDE] + w[:SIDE], (s if i % 2 else w)[SIDE]


def table(rd, mem, W, lists):
    import torch
    from eval.r7_bits_lib import words_after, words_table
    if hasattr(rd, 'slow'): return np.stack([words_after(rd, mem, [[t for w in W[:i] for t in w]] * len(L), L).numpy() for i, L in enumerate(lists)])
    return np.stack(words_table(rd, mem, W, lists))


def one(rd, clips, i, place, enc):
    """Arrays (ways, words, 102) and (16, words, 102): log p of the 100 listed words, the true word, and the system's own first choice."""
    import cv2, torch
    from eval.r7_bits_lib import first_choice, words_after, ctc_prefix
    c = clips[i]; x = c['crops']; W = [rd.pieces(w) for w in c['text'].split()]; before = [[t for w in W[:n] for t in w] for n in range(len(W))]
    H = first_choice(rd, [enc(i)], before); lists = [[rd.pieces(w) for w in p['words']] + [W[n], H[n]] for n, p in enumerate(place)]; mix, other = others(clips, i)
    blur = lambda s: np.stack([cv2.GaussianBlur(f, (0, 0), s) for f in x]); same = dict(still=np.repeat(x[len(x) // 2][None], len(x), 0), blank=np.full_like(x, round(0.421 * 255)), **{f'blur {b:g}': blur(b) for b in BLUR})
    mems = dict(video=enc(i), foreign=enc(other), **{k: rd.encode(v) for k, v in same.items()})
    out = dict(own=np.stack([table(rd, mems[w], W, lists) for w in WAYS]).astype(np.float32), mix=np.stack([table(rd, enc(j), W, lists) for j in mix]).astype(np.float32), first=np.array([rd.word(h) for h in H]))
    if getattr(rd, 'lm', None) is not None: out['applm'] = words_after(rd, None, before, W, True).numpy()
    if hasattr(rd, 'ctc'):
        ids = [t for w in W for t in w]; ends = np.cumsum([0] + [len(w) for w in W]); q = lambda m: ctc_prefix(rd.ctc(m), ids)[ends]
        out['ctc'] = np.stack([np.diff(q(mems[w])) for w in WAYS] + [np.diff(np.logaddexp.reduce(np.stack([q(enc(j)) for j in mix]), 0))])
    return out


def read(name, lists, folder, jobs, first=0, rd=None):
    import torch
    from eval.openbench import load
    from eval.r7_bits_lib import reader
    torch.set_num_threads(1); clips = load('dev'); places = json.load(open(lists)); rd = rd or reader(name); out = f'{folder}/{name}'; os.makedirs(out, exist_ok=True)
    order = np.random.default_rng(0).permutation(len(clips))[:first or None]; todo = [int(i) for i in order if not os.path.exists(f'{out}/{clips[i]["id"]}.npz')]; print(name, len(todo), 'to go', flush=True); pids = []
    for j in range(jobs):
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try:
            memo = {}; t0 = time.time()
            def enc(i):
                if i not in memo: memo[i] = rd.encode(clips[i]['crops'])
                return memo[i]
            with torch.no_grad():
                for k, i in enumerate(todo[j::jobs], 1):
                    f = f'{out}/{clips[i]["id"]}'; np.savez_compressed(f + '.part.npz', **one(rd, clips, i, places[clips[i]['id']]['places'], enc)); os.replace(f + '.part.npz', f + '.npz')
                    if j == 0 and k % 5 == 0: print(f'{k} of {len(todo[j::jobs])}, {(time.time() - t0) / k:.1f} s each', flush=True)
            code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    bad = sum(bool(os.waitpid(p, 0)[1]) for p in pids); print('BITSFAILED' if bad else 'BITSREAD', name, flush=True); return not bad


def free(name, lists, folder, jobs, first=0, rd=None):
    """FOLDER/NAME.free.jsonl: what the system reads when it gets only its own words before, one likeliest word after another. Holds texts: outside git."""
    import torch
    from eval.openbench import load
    from eval.r7_bits_lib import first_choice, reader
    torch.set_num_threads(1); clips = load('dev'); path = f'{folder}/{name}.free.jsonl'; done = {json.loads(l)['id'] for l in open(path)} if os.path.exists(path) else set(); rd = rd or reader(name)
    todo = [int(i) for i in np.random.default_rng(0).permutation(len(clips))[:first or None] if clips[i]['id'] not in done]; pids = []; print(name, len(todo), 'to read freely', flush=True)
    for j in range(jobs):
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try:
            with torch.no_grad():
                for i in todo[j::jobs]:
                    mem = rd.encode(clips[i]['crops']); ids, words, most = [], [], max(1, len(clips[i]['crops']) // 5)
                    while len(words) < most:
                        w = first_choice(rd, [mem], [ids])[0]
                        if w == [rd.end]: break
                        ids = ids + w; words.append(rd.word(w))
                    with open(path, 'a') as f: f.write(json.dumps(dict(id=clips[i]['id'], text=' '.join(words), full=len(words) == most)) + '\n')
            code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    bad = sum(bool(os.waitpid(p, 0)[1]) for p in pids); print('FREEFAILED' if bad else 'FREEREAD', name, flush=True); return not bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['read', 'free', 'report', 'beyond', 'harder', 'planted', 'sums', 'compare', 'decide']); ap.add_argument('files', nargs='+'); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--first', type=int, default=0); a = ap.parse_args()
    if a.what == 'read': sys.exit(0 if read(*a.files, a.jobs, a.first) else 1)
    if a.what == 'free': sys.exit(0 if free(*a.files, a.jobs, a.first) else 1)
    from eval import r7_bits_report as r
    getattr(r, a.what)(*a.files)
