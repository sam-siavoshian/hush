"""Everything the app has after reading a clip, for docs/research/r7_lost.md. Needs main's code and the fetched dev clips.
  FLARE=flare.pt python eval/r7_lost_read.py OUT_DIR [--procs 4]      # texts inside: stays outside git; resumable"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np


def main(out, procs):
    import torch
    from eval.openbench import DATA, meta
    from eval.r7_long_measure import fork
    from hush.adapt import Tokenizer
    from hush.ensemble import SECOND_MODEL
    from hush.flare_vote import FlareVoter
    from hush.recognizer import Recognizer
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    os.makedirs(out, exist_ok=True); torch.set_num_threads(1); two = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True); three = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True, flare=FlareVoter(os.environ['FLARE'])); tok = Tokenizer(two.token_list); eos = len(two.token_list) - 1
    todo = [c['id'] for c in meta('dev') if not os.path.exists(f'{out}/{c["id"]}.json')]; print(len(todo), 'to read', flush=True)
    def words(enc, text):
        """per word: log-probability of its pieces under each decoder, given the reading before it"""
        ids = [int(t) for t in tok(text)]; y = torch.tensor([[eos] + ids]); L = []
        for m, e in zip(two.models(), enc): L.append(m.decoder(y, subsequent_mask(y.shape[1])[None], e[None], None)[0].log_softmax(-1)[0, torch.arange(len(ids)), torch.tensor(ids)].tolist())
        W = []
        for k, t in enumerate(ids):
            if two.token_list[t].startswith('▁') or not W: W.append([0., 0., 0])
            W[-1][0] += L[0][k]; W[-1][1] += L[1][k]; W[-1][2] += 1
        return W
    def work(j):
        t0 = time.time()
        for n, i in enumerate(todo[j::procs], 1):
            x = np.load(f'{DATA}/clips/{i}.npy'); r = {}
            with torch.no_grad():
                for name, rec in (('two', two), ('three', three)):
                    h = rec(x, nbest=40); r[name] = [dict(text=q['text'], score=float(q['score']), ntok=q['ntok'], scores={k: float(v) for k, v in q['scores'].items()}) for q in h]
                    if name == 'two': enc = two.encode(x)
                    r[name + '_words'] = words(enc, h[0]['text']) if h and h[0]['text'] else []
            json.dump(r, open(f'{out}/{i}.json', 'w'))
            if j == 0 and n % 10 == 0: print(n, 'of', len(todo[j::procs]), f'{(time.time() - t0) / n:.0f} s each', flush=True)
    print('failed:', fork(procs, work))


if __name__ == '__main__': main(sys.argv[1], int(sys.argv[sys.argv.index('--procs') + 1]) if '--procs' in sys.argv else 4)
