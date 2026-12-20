"""End-to-end check of the optional encoder engines inside the Recognizer (run under the heavy lock):
1. the n-best lists with the chosen engine equal plain PyTorch's on real clips;
2. loading a personal adapter (which changes encoder weights) stops the use of the exported graph made for the
   old weights, and the output equals plain PyTorch with the adapter;
3. unloading the adapter brings the exported graph back.
Appends a summary to eval/accel_results.log."""
import os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
torch.set_num_threads(int(os.environ.get('THREADS', '2')))
from eval import usr_clips
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer

N = int(os.environ.get('N', '8'))
clips = [c for c, _ in usr_clips.load('A')[40:40 + N]]
SINGLE = os.environ.get('SINGLE') == '1'  # one model: fits under 2.3 GB on the shared machine
rec = Recognizer(beam=20, second_model=None if SINGLE else SECOND_MODEL, quantize=os.environ.get('Q8', '1') == '1')


def run():
    t = time.time(); outs = [[h['text'] for h in rec(c)] for c in clips]
    return outs, (time.time() - t) / len(clips)


def names():
    return [getattr(rec.accel.chosen.get(id(m.encoder)), 'name', 'PyTorch') if rec.accel else 'PyTorch' for m in rec.models()]


plain, t_plain = run()
from hush import accel
import glob
for f in glob.glob(os.path.join(accel.HOME, '*', 'choice.json')):
    os.remove(f)
if os.environ.get('FORCE') == '1':  # this checks the plumbing, not the speed: take any correct engine
    accel.MIN_GAIN = 100.0
used = rec.enable_accel(verbose=True)
n1 = names(); fast, t_fast = run()
same_top = sum(a[0] == b[0] for a, b in zip(plain, fast)); same_all = sum(a == b for a, b in zip(plain, fast))

# a stand-in personal adapter: nudge the front-end's first convolution of both models
sd = {'main': {}} if os.environ.get('SINGLE') == '1' else {'main': {}, 'second': {}}
for key, m in (('main', rec.model),) + (() if SINGLE else (('second', rec.model2),)):
    w = dict(m.named_parameters())['encoder.frontend.frontend3D.0.weight']
    sd[key]['encoder.frontend.frontend3D.0.weight'] = (w * 1.05).detach().clone()
f = os.path.join(tempfile.mkdtemp(), 'adapter.pt'); torch.save(sd, f)
assert rec.load_adapter(f)
with_adapter, _ = run(); n2 = names()
acc = rec.accel; rec.accel = None
with_adapter_plain, _ = run(); rec.accel = acc
adapter_ok = sum(a == b for a, b in zip(with_adapter, with_adapter_plain))
changed = sum(a != b for a, b in zip(with_adapter_plain, plain))
rec.unload_adapter()
back, _ = run(); n3 = names()
back_ok = sum(a == b for a, b in zip(back, fast))
line = (f'[integration] {time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())} {N} LRS3 clips, {'one model' if SINGLE else 'two models'}, beam 20, {'8-bit' if rec.quantize else 'full-precision'} decoders: engines {n1}; '
        f'identical 10-best lists {same_all}/{N}, identical first choice {same_top}/{N}; '
        f'{t_plain:.2f}s -> {t_fast:.2f}s per sentence (shared CPU, {torch.get_num_threads()} threads{", engine forced" if os.environ.get("FORCE") == "1" else ""}). '
        f'With an adapter loaded: engines {n2}, output equals plain PyTorch with the adapter on {adapter_ok}/{N} '
        f'(the adapter changed {changed}/{N} lists, so a stale graph would show). After unloading: engines {n3}, equal to before on {back_ok}/{N}.')
print(line)
for f in glob.glob(os.path.join(accel.HOME, '*', 'choice.json')):
    os.remove(f)  # a forced choice must not stay
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'accel_results.log'), 'a').write(line + '\n')
