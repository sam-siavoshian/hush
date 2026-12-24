"""Take-to-take noise for the study's power calculation: the same person saying the same sentence again (CREMA-D, the
authors' GitHub, ODbL; 16 speakers x 12 sentences x 6 moods). For every clip: word errors (one model, beam 10) and the loss of
the true sentence per word piece.   python eval/r6_silent_cremad.py crops | score"""
import sys, os, glob, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
D = '/home/user/data/cremad'
SENT = dict(IEO="IT'S ELEVEN O'CLOCK", TIE='THAT IS EXACTLY WHAT HAPPENED', IOM="I'M ON MY WAY TO THE MEETING", IWW='I WONDER WHAT THIS IS ABOUT', TAI='THE AIRPLANE IS ALMOST FULL', MTI='MAYBE TOMORROW IT WILL BE COLD',
            IWL='I WOULD LIKE A NEW ALARM CLOCK', ITH='I THINK I HAVE A DOCTOR\'S APPOINTMENT', DFA="DON'T FORGET A JACKET", ITS="I THINK I'VE SEEN THIS BEFORE", TSI='THE SURFACE IS SLICK', WSI="WE'LL STOP IN A COUPLE OF MINUTES")


def crop(f):
    import silent_raw as R
    o = f[:-4] + '.npy'
    if not os.path.exists(o):
        c, _ = R.video_to_crops(f, height=None)
        if c is not None: np.save(o, c)


def init():
    global rec, tok; import torch; torch.set_num_threads(1)
    from hush.recognizer import Recognizer
    from hush.adapt import Tokenizer
    rec = Recognizer(device='cpu', beam=10, quantize=True); tok = Tokenizer(rec.token_list); rec.fp = None


def score(f):
    import torch
    from hush.adapt import loss_fn, to_input
    from hush.trainer import word_errors
    c = np.load(f); a, s, e = os.path.basename(f).split('_')[:3]; t = SENT[s]; ys = tok(t)
    with torch.no_grad(): l = float(loss_fn(rec.model, to_input(c), ys)) / len(ys)
    h = rec(c, nbest=1); y = h[0]['text'] if h else ''
    return dict(actor=a, sent=s, mood=e, err=word_errors(t, y), words=len(t.split()), loss=l, frames=len(c), hyp=y)


if __name__ == '__main__':
    if sys.argv[1] == 'crops':
        with mp.Pool(4) as p: p.map(crop, sorted(glob.glob(f'{D}/*.flv')), chunksize=8)
    else:
        with mp.Pool(4, init) as p: R = p.map(score, sorted(glob.glob(f'{D}/*.npy')), chunksize=4)
        json.dump(R, open(f'{D}/scores.json', 'w')); print(len(R), 'WER', 100 * sum(r['err'] for r in R) / sum(r['words'] for r in R))
