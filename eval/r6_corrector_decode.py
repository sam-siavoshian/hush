"""Decode real clips the way the app does (two models voting, beam 20, 8-bit decoders and LM) and keep what a
corrector needs: every ended hypothesis (up to 40) with the per-scorer parts, plus both encoder outputs so that new
sentences can be scored by the lip models later (teacher-forced, eval/mbr_lib.score_all). Resumable.

    python eval/r6_corrector_decode.py --source openbench:dev --out /home/user/data/corr/real_obdev
Sources: openbench:<part> (eval/openbench.py), cohort:<group>:<split> (eval/cohort.py), cremad (eval/e2e_cremad.py).
Writes <out>.jsonl (one row per clip: name, ref, context, hyps) and <out>_enc/<name>.pt.
"""
import argparse, os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch


def clips(source):
    """[(name, crops, text, context)] where context is the text of the clips before it in the same recording, if known."""
    kind, *rest = source.split(':')
    if kind == 'openbench':
        from eval import openbench as ob
        return [(c['id'], c['crops'], c['text'], c.get('context') or '', c.get('speaker')) for c in ob.load(rest[0])]
    if kind == 'cohort':
        from eval import cohort
        out = []
        for s in cohort.speakers(rest[0]):
            out += [(n, c, t, '') for n, c, t in cohort.load(s, rest[1])]
        return out
    raise ValueError(source)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from eval.mbr_lib import hyps_of, score_all
    rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True)
    os.makedirs(a.out + '_enc', exist_ok=True)
    done = {json.loads(l)['name'] for l in open(a.out + '.jsonl')} if os.path.exists(a.out + '.jsonl') else set()
    items = clips(a.source)
    if a.limit: items = items[:a.limit]
    with open(a.out + '.jsonl', 'a') as f, torch.no_grad():
        for it in items:
            name, crops, text = it[:3]; ctx = it[3] if len(it) > 3 else ''; spk = it[4] if len(it) > 4 else None
            if name in done: continue
            t0 = time.time()
            e1, e2 = rec.encode(crops)
            t1 = time.time()
            rec._set_second(e2)
            hs = hyps_of(rec, rec.beam_search(e1))[:40]
            t2 = time.time()
            sc = score_all(rec, [h['toks'] for h in hs], e1, e2) if hs else []
            for h, s in zip(hs, sc): h['tf'] = s
            torch.save(dict(e1=e1.half(), e2=e2.half()), f'{a.out}_enc/{name}.pt')
            f.write(json.dumps(dict(name=name, ref=text, context=ctx, speaker=spk, frames=int(e1.shape[0]), hyps=hs,
                                    sec=dict(enc=round(t1 - t0, 3), beam=round(t2 - t1, 3)))) + '\n'); f.flush()
            print(name, round(t2 - t0, 2), '|', text, '|', hs[0]['text'] if hs else '', flush=True)


if __name__ == '__main__':
    main()
