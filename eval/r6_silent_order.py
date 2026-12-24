"""SSR7000's public copy has no transcripts, only names timit-1 ... timit-2342. The prompts were TIMIT's 2,342 sentences.
Do clip numbers follow TIMIT's own numbering? NLTK's TIMIT sample (distributed by permission of LDC) lists 130 of the
sentences with their numbers. For each, score the text against the clips around the predicted position (attention + CTC
loss of the lip model): under the right rule one offset wins for most sentences, under a wrong one it is chance.
  python eval/r6_silent_order.py [first] [last]"""
import sys, os, re, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, multiprocessing as mp
PROMPTS = '/home/user/data/nltk_timit/timit/prompts.txt'; OFF = range(-3, 5)


def prompts():
    out = []
    for l in open(PROMPTS):
        m = re.match(r'(.*) \((s[aix])(\d+)\)\s*$', l)
        if m: out.append((m[1], m[2], int(m[3])))
    return out


def position(kind, n):       # sa1, sa2, sx1..sx450, si451.. in one list, counted from 1
    return n if kind == 'sa' else n + 2


def init():
    global rec, tok
    torch.set_num_threads(1)
    from hush.recognizer import Recognizer
    from hush.adapt import Tokenizer
    rec = Recognizer(device='cpu', beam=1); tok = Tokenizer(rec.token_list)


@torch.no_grad()
def job(p):
    from hush.adapt import loss_fn, to_input
    import r6_silent_ssr as S
    text, kind, n = p; out = {}; ys = tok(text)
    for o in OFF:
        k = position(kind, n) + o
        if 1 <= k <= 2342:
            c = S.crops(f'{S.ROOT}/timit/timit-{k}.mp4', 0.31, 2.0)
            if c is not None and len(c) > len(ys): out[o] = round(float(loss_fn(rec.model, to_input(c), ys)), 3)
    return kind, n, out


if __name__ == '__main__':
    P = prompts()[int(sys.argv[1]):int(sys.argv[2])]; R = []
    with mp.Pool(3, init) as pool:
        for r in pool.imap_unordered(job, P): R.append(r)
    win = {o: 0 for o in OFF}
    for k, n, o in sorted(R): b = min(o, key=o.get); win[b] += 1; print(k, n, "best offset", b, "loss there", o[b], "next best", sorted(o.values())[1])
    print('wins per offset', win)
    json.dump(R, open(f'/tmp/order_{sys.argv[1]}.json', 'w'))
