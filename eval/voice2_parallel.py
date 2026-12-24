"""Does training the two models side by side save wall time? The app trains model 1 and then model 2, each with all
CPU threads. This times the same training steps (hush.adapt's loss, front end + norms, one clip per step) three ways
on a few voiced clips of one actor: one model with 1, 2 and 4 threads, and both models at once in two Python threads
with 2 CPU threads each (torch releases the interpreter lock inside its operations). Timing only; nothing is saved
but one line in eval/voice2_results.log. Run under the heavy lock.
"""
import argparse, threading, resource
import torch
from voice2_lib import *
from selfadapt_lib import _mmap_load

ap = argparse.ArgumentParser(); ap.add_argument('--actor', default='M007'); ap.add_argument('--clips', type=int, default=8)
a = ap.parse_args()
_mmap_load()
A = adapt_module()
from hush.recognizer import B, ROOT
from hush.ensemble import SECOND_MODEL, map_keys
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E

args = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); args = args if isinstance(args, dict) else args[2]
units = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
tok = A.Tokenizer(token_list)
lab = json.load(open(f'{V}/labels/{a.actor}_w150.json'))
data = [(crops(a.actor, n), tok(t)) for n, t in list(lab.items())[:a.clips]]
frames = sum(len(c) for c, _ in data)


def make(which):
    m = E2E(len(token_list), argparse.Namespace(**args))
    m.load_state_dict(torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth', map_location='cpu') if which == 1
                      else map_keys(torch.load(SECOND_MODEL, map_location='cpu', weights_only=True)))
    names = A.trainable_names(m, 'frontend+norms'); params = dict(m.named_parameters())
    for n, p in params.items():
        p.requires_grad = n in names
    return m, torch.optim.AdamW([params[n] for n in names], lr=1e-6)


def steps(m, opt, seed=0):
    rng = np.random.default_rng(seed); m.train(); A._freeze_bn(m)
    for c, ys in data:
        x = A.time_mask(A.to_input(A.augment(c, rng, False), rng), rng)
        loss = A.loss_fn(m, x, ys); opt.zero_grad(); loss.backward(); opt.step()


m1, o1 = make(1); m2, o2 = make(2)
torch.set_num_threads(4); steps(m1, o1); steps(m2, o2)   # warm up
res = {}
for th in (1, 2, 4):
    torch.set_num_threads(th); t0 = time.time(); steps(m1, o1); res[f'one_model_{th}_threads_ms_per_frame'] = round(1000 * (time.time() - t0) / frames, 2)
torch.set_num_threads(4); t0 = time.time(); steps(m1, o1); steps(m2, o2); seq = time.time() - t0
torch.set_num_threads(2)
ts = [threading.Thread(target=steps, args=(m, o)) for m, o in ((m1, o1), (m2, o2))]
t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; par = time.time() - t0
log2(step='parallel_timing', actor=a.actor, clips=len(data), frames=frames, **res, both_one_after_the_other_4_threads_s=round(seq, 1),
     both_side_by_side_2_threads_each_s=round(par, 1), speedup=round(seq / par, 2), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
