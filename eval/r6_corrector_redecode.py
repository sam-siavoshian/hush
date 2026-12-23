"""Q3 in the beam: decode real clips again from their cached encoder outputs (eval/r6_corrector_decode.py) with a
different language model in the beam search and/or a different LM weight. Otherwise the app's search (two models
voting, beam 20, 8-bit decoders and LM).

    python eval/r6_corrector_redecode.py --run /home/user/data/corr/real_obdev --lm lm_step2500.pth --w 0.3 \
        --out /home/user/data/corr/redec_obdev_ft_w0.3.jsonl
Output rows: {"id", "nbest": [{"text", "score"}]} (eval/openbench.py's run format), plus seconds.
"""
import argparse, os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--lm', default=''); ap.add_argument('--w', type=float, default=0.3); ap.add_argument('--mix', type=float, default=1.0,
                    help='weight-space interpolation: shipped*(1-mix) + fine-tuned*mix')
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from eval.mbr_lib import load_decoders, hyps_of
    from eval.r6_corrector_lm import load_lm
    from hush.recognizer import _quantize
    rec, _ = load_decoders(20)
    bs = rec.beam_search
    if a.lm:
        lm = load_lm()
        if a.mix < 1.0:
            sd0 = {k: v.clone() for k, v in lm.state_dict().items()}
            ft = torch.load(a.lm, map_location='cpu')
            lm.load_state_dict({k: (1 - a.mix) * sd0[k] + a.mix * ft[k] for k in sd0})
        else:
            lm.load_state_dict(torch.load(a.lm, map_location='cpu'))
        _quantize(lm)
        bs.scorers['lm'] = lm; bs.full_scorers['lm'] = lm
    bs.weights['lm'] = a.w
    rows = [json.loads(l) for l in open(a.run + '.jsonl')]
    if a.limit: rows = rows[:a.limit]
    done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, 'a') as f, torch.no_grad():
        for r in rows:
            if r['name'] in done: continue
            enc = torch.load(f'{a.run}_enc/{r["name"]}.pt'); e1, e2 = enc['e1'].float(), enc['e2'].float()
            t = time.time(); rec._set_second(e2); hs = hyps_of(rec, bs(e1))[:10]; t = time.time() - t
            f.write(json.dumps(dict(id=r['name'], nbest=[dict(text=h['text'], score=h['score']) for h in hs], sec=round(t, 3))) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
