"""A trained verifier: a small layer that reads PHONEMES (39 + blank, CTC) from the encoder outputs both models already
computed, trained on the true sentences of splits A and C only, tested on talks it has not seen (folds by talk).
Its opinion of a sentence is log P(phonemes of the sentence | video), with no language model and other units than the
word pieces of the lip models.
    lane.sh short .venv/bin/python eval/r6_lattice_phone.py --tag lin
Writes OUT/phone_<tag>.pkl: {clip: scores of today's top 20 sentences (same order as the beam list)}; clips of B are
scored by the average of the folds' layers, none of which saw a talk of B."""
import sys, os, re, json, time, argparse, pickle, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_lattice_lib import OUT, Data

PHONES = 'AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split()
LETTERS = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'AE B K D EH F G HH IH JH K L M N AA P K R S T AH V W K Y Z'.split()))


def load_prons():
    P = {}
    for l in open('/home/user/data/ctx/cmudict.dict'):
        p = l.split('#')[0].split(); w = p[0].upper()
        if '(' not in w and len(p) > 1: P[w] = [PHONES.index(re.sub(r'\d', '', x)) + 1 for x in p[1:]]
    return P


def phones(P, text):
    out = []
    for w in text.split():
        q = P.get(w) or P.get(w.rstrip("'S")) or [PHONES.index(LETTERS[ch]) + 1 for ch in w if ch in LETTERS]
        out += q
    return out


def main():
    import torch, torch.nn as nn, torch.nn.functional as F
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='lin'); ap.add_argument('--folds', type=int, default=5); ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--hidden', type=int, default=0); ap.add_argument('--drop', type=float, default=0.3); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--feats', default='', help='comma list of eval/r6_lattice_mid.py features (f1,l41,l81,...) instead of the final encoder outputs'); ap.add_argument('--with_b', action='store_true')
    a = ap.parse_args(); torch.set_num_threads(1); torch.manual_seed(0)
    P = load_prons(); talk = {m['i']: m['talk'] for m in json.load(open('/home/user/data/ctx/meta.json'))}
    Ds = {s: Data(s, enc=not a.feats) for s in ('A', 'C') + (('B',) if a.with_b else ())}
    get = (lambda D, i: torch.cat([torch.from_numpy(np.load(f'{OUT}/mid/{k}/{i}.npy').astype(np.float32)) for k in a.feats.split(',')], 1)) if a.feats else (lambda D, i: torch.cat(D.enc(i), 1).float())
    X, clips = {}, []
    for s, D in Ds.items():
        for c in D.clips: X[c['i']] = get(D, c['i']); clips.append((s, c))
    btalk = {talk[c['i']] for c in Data('B', enc=False).clips}
    train = [c for s, c in clips if s != 'B' and talk[c['i']] not in btalk]
    fold = lambda c: int(hashlib.md5(talk[c['i']].encode()).hexdigest(), 16) % a.folds
    out = {}; t0 = time.time(); in_b = {c['i'] for s, c in clips if s == 'B'}
    for f in range(a.folds):
        tr = [c for c in train if fold(c) != f]; te = [c for s, c in clips if s == 'B' or fold(c) == f]
        Z = torch.cat([X[c['i']] for c in tr]); mu, sd = Z.mean(0), Z.std(0) + 1e-3; V = len(PHONES) + 1; dim = Z.shape[1]
        net = nn.Sequential(nn.Dropout(a.drop), nn.Linear(dim, V)) if not a.hidden else nn.Sequential(nn.Dropout(a.drop), nn.Linear(dim, a.hidden), nn.GELU(), nn.Dropout(a.drop), nn.Linear(a.hidden, V))
        opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd); steps = a.epochs * ((len(tr) + 15) // 16); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
        Y = {c['i']: phones(P, c['ref']) for c in tr}
        for ep in range(a.epochs):
            net.train(); order = torch.randperm(len(tr)).tolist(); tot = 0
            for b in range(0, len(order), 16):
                cs = [tr[k] for k in order[b:b + 16]]; xs = [(X[c['i']] - mu) / sd for c in cs]
                up = [x.repeat_interleave(2, 0) for x in xs]                 # fast speech has more phonemes than 40 ms frames
                lp = net(nn.utils.rnn.pad_sequence(up)).log_softmax(-1)
                ys = [torch.tensor(Y[c['i']]) for c in cs]
                loss = F.ctc_loss(lp, torch.cat(ys), torch.tensor([len(u) for u in up]), torch.tensor([len(y) for y in ys]), zero_infinity=True)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(cs)
        net.eval(); ver = 0; n = 0
        with torch.no_grad():
            for c in te:
                x = ((X[c['i']] - mu) / sd).repeat_interleave(2, 0); lp = net(x).log_softmax(-1); H = [phones(P, h['text']) for h in c['hyps'][:20]]
                def score(H): return -F.ctc_loss(lp.unsqueeze(1).expand(-1, len(H), -1), torch.tensor([p for h in H for p in h]), torch.full((len(H),), len(x)), torch.tensor([len(h) for h in H]), reduction='none')
                s = score(H).numpy(); s[~np.isfinite(s)] = -1e3
                out[c['i']] = out.get(c['i'], 0) + s / a.folds if c['i'] in in_b else s
                y = phones(P, c['ref']); g = [k for k in torch.unique_consecutive(lp.argmax(1)).tolist() if k]
                from rapidfuzz.distance import Levenshtein
                ver += Levenshtein.distance(g, y); n += len(y)
        print(f'fold {f}: {len(tr)} clips, final loss {tot / len(tr):.3f}, phoneme error rate on unseen talks {100 * ver / n:.1f}%, {time.time() - t0:.0f} s', flush=True)
    pickle.dump(out, open(f'{OUT}/phone_{a.tag}.pkl', 'wb'))


if __name__ == '__main__': main()
