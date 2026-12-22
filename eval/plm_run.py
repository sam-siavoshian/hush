"""Personal language model inside the beam search, on LRS3 test clips with the real text of the same talk.
Decodes the cached encoder outputs of a split (A = clips 0-199, B = 300-499, C = the other 261; eval.plm_lib.enc_cache) with
the app's default decoder (two models voting, beam 20, 8-bit) and, per clip, a personal model built from the text
the arm allows (eval/plm_lib.arm_text). Writes 10-best lists to /home/user/data/plm/run_<split>_<arm>_<tag>.jsonl.
Run under the heavy lock:  flock /home/user/data/locks/heavy.lock python eval/plm_run.py --split A --arms base,w300
Arms: base | w100 w300 w500 before rest (+ n25 = 25% of words wrong, + x = text of an unrelated talk) |
      vocab-<arm> (the existing vocabulary biasing given the rare words of the same text, weight 1.0)."""
import sys, os, json, time, argparse, ctypes
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.plm_lib import P, split_ids, enc_cache, arm_text
ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--arms', default='base')
ap.add_argument('--cfg', default='{}', help='PersonalLM settings as JSON, e.g. {"order":3,"alpha":8}'); ap.add_argument('--tag', default='d')
ap.add_argument('--threads', type=int, default=2); ap.add_argument('--beam', type=int, default=20); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads); cfg = json.loads(a.cfg)
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
from hush.plm import PersonalLM
from hush import bias
ids = split_ids(a.split)
meta = json.load(open('/home/user/data/ctx/meta.json'))
c = torch.load(enc_cache(a.split), mmap=True)
rec = Recognizer(device='cpu', beam=a.beam, second_model=SECOND_MODEL, quantize=True); assert rec.voting
trim = ctypes.CDLL('libc.so.6').malloc_trim
for arm in a.arms.split(','):
    out = f'{P}/run_{a.split}_{arm}' + ('' if arm == 'base' else f'_{a.tag}') + (f'_beam{a.beam}' if a.beam != 20 else '') + '.jsonl'
    done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
    with open(out, 'a') as f:
        for k, i in enumerate(ids[:a.limit or None]):
            if i in done: continue
            words = 0
            if arm.startswith('vocab-'):
                rec.set_personal_lm(None); text = arm_text(i, arm[6:]); w = bias.rare_words(text) if text else []
                rec.set_vocabulary(w, 1.0); words = len(w)
            elif arm != 'base':
                plm = PersonalLM(rec.token_list, **cfg); plm.add(arm_text(i, arm)); words = len(plm)
                rec.set_personal_lm(plm if len(plm) else None)
            t0 = time.perf_counter(); nb = rec.decode((c['e1'][k], c['e2'][k]), 10); sec = time.perf_counter() - t0
            f.write(json.dumps(dict(i=i, ref=meta[i]['ref'], nbest=nb, sec=round(sec, 3), n=words)) + '\n'); f.flush()
            if k % 20 == 0: print(arm, i, round(sec, 2), meta[i]['ref'], '|', nb[0]['text'] if nb else '', flush=True)
            trim(0)
    rec.set_personal_lm(None)
    if arm.startswith('vocab-'): rec.set_vocabulary([], 1.0)
