"""Seconds per LLM call of the fusion for 1-40 new words, in bfloat16, 32-bit and with 8-bit linear layers; and how far 8-bit moves the scores.
  lane.sh short .venv/bin/python eval/r6_fusion_bench.py"""
import sys, os, time, json, gc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from eval.r6_fusion_lib import CTX, NEUTRAL, token_list
from hush.fusion import WordTree
os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
def quantize(lm, head_bf16=False):
    """8-bit weights in the LLM's layers, in place: a quarter of the 32-bit memory traffic. The word table (input and output
    embedding) stays as it is, or goes to bfloat16."""
    from hush.recognizer import _quantize
    _quantize(lm.model)
    if head_bf16:
        w = torch.nn.Parameter(lm.get_input_embeddings().weight.to(torch.bfloat16), requires_grad=False)
        lm.get_output_embeddings().weight = w; lm.get_input_embeddings().weight = w
        lm.get_input_embeddings().register_forward_hook(lambda m, i, o: o.float())
    return lm


torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
name = 'Qwen/Qwen2.5-0.5B'; tok = AutoTokenizer.from_pretrained(name); c = json.load(open(CTX)); ctx = [c[str(i)]['b'] for i in range(0, 60, 12) if 'b' in c[str(i)]]
W = 'about from that work people house green dog cat sun moon tree car road sea fish bird hand foot eye one two three four five six ten red blue old new big small day night year time way man boy'.upper().split()
ref = None
for kind in sys.argv[1].split(',') if len(sys.argv) > 1 else ('bf16', 'int8', 'int8+bf16head'):
    lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if kind == 'bf16' else torch.float32).eval()
    if kind.startswith('int8'):
        quantize(lm, head_bf16='head' in kind)
    t = WordTree(lm, tok, token_list()); t.root(NEUTRAL); m = t.mark(); out = {}; S = []; ts = []
    for x in ctx:
        t.rewind(m); a = time.time(); n = t.root(x); ts.append(time.time() - a); m2 = t.mark()
        for B in (1, 5, 10, 20, 40):
            for rep in range(3):
                t.rewind(m2); a = time.time(); t.prepare([(n, w, True) for w in W[:B]]); out.setdefault(B, []).append(time.time() - a)
        S += [t.word(n, w)[0] for w in W] + [t.word(n, w)[0] for w in W] + [t.ends[t.word(n, w)[1]] for w in W]
    S = np.array(S); ref = S if ref is None else ref
    pss = int(next(l for l in open('/proc/self/smaps_rollup') if l.startswith('Pss:')).split()[1]) / 1e6
    print(kind, torch.get_num_threads(), 'thread(s); context', round(np.median(ts), 2), 's; new words -> s', {B: round(float(np.median(v)), 3) for B, v in out.items()}, 'score change: mean', round(float((S - ref).mean()), 3), 'sd', round(float((S - ref).std()), 3), f'memory {pss:.2f} GB, load {os.getloadavg()[0]:.1f}', flush=True)
    del lm, t; gc.collect()
