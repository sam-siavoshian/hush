"""Hush's candidate lists for a confirmation set no setting was tuned on: split C = the 261 LRS3 test clips that are in
neither A nor B (200-299 and 500-660). Decoded the way the app decodes (two models voting, beam 20, 8-bit decoders,
hush/fast.py), same row format as eval/mbr_nbest.py (fused list only), plus both encoder outputs for later scoring.

Memory: decoders and LM as in eval/mbr_lib.py (about 1 GB); the two encoders are file-backed (mmap + assign).
    OMP_WAIT_POLICY=PASSIVE python eval/third_hush_c.py --threads 2
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval import third_lib as T
from eval.mbr_lib import load_decoders, hyps_of, score_all

ap = argparse.ArgumentParser(); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--top', type=int, default=30)
a = ap.parse_args(); torch.set_num_threads(a.threads)
out, encp = f'{T.OUT}/nbest_C.jsonl', f'{T.OUT}/enc_C.pt'
done = T.read_jsonl(out)
encs = torch.load(encp, weights_only=True) if os.path.exists(encp) else {}
done = {i: r for i, r in done.items() if i in encs}


def encoder(path, second):
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from hush.ensemble import map_keys
    with torch.device('meta'):
        m = E2E(len(rec.token_list), rec.train_args)
    sd = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    m.load_state_dict(map_keys(sd) if second else sd, assign=True)
    for mod in m.modules():
        for k, v in list(vars(mod).items()):
            if isinstance(v, torch.Tensor) and v.device.type == 'meta': setattr(mod, k, None)
    return m.eval().encoder


rec, _ = load_decoders(20)
from hush.recognizer import Recognizer, B
from hush.ensemble import SECOND_MODEL
enc1, enc2 = encoder(f'{B}/models/LRS3_V_WER19.1/model.pth', False), encoder(SECOND_MODEL, True)
with open(out, 'a') as f, torch.no_grad():
    for n, (i, v, ref) in enumerate(T.clips('C')[:a.limit or None]):
        if i in done: continue
        t0 = time.time(); x = Recognizer.normalize(v).unsqueeze(0)
        e1, e2 = enc1(x, None)[0].squeeze(0), enc2(x, None)[0].squeeze(0); t1 = time.time()
        rec._set_second(e2); hs = hyps_of(rec, rec.beam_search(e1)); t2 = time.time()
        hyps = [dict(text=h['text'], toks=h['toks'], beam={'fused': h['score']}, rank={'fused': r}, beam_parts=h['scores']) for r, h in enumerate(hs)]
        todo = hyps[:a.top]
        for u, s in zip(todo, score_all(rec, [u['toks'] for u in todo], e1, e2) if todo else []): u['sc'] = s
        encs[i] = (e1.clone(), e2.clone())
        if n % 20 == 0: torch.save(encs, encp)
        f.write(json.dumps(dict(i=i, ref=ref, frames=len(v), hyps=hyps, sec=dict(enc=round(t1 - t0, 3), fused=round(t2 - t1, 3)))) + '\n'); f.flush()
        print(i, f'enc {t1 - t0:.2f}s search {t2 - t1:.2f}s {len(hyps)} |', ref, '|', hyps[0]['text'] if hyps else '', flush=True)
torch.save(encs, encp)
