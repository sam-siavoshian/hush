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
    ap = argparse.ArgumentParser(); ap.add_argument('--run', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--lm', default=''); ap.add_argument('--w', type=float, default=0.3); ap.add_argument('--mix', type=float, default=1.0,
                    help='weight-space interpolation: shipped*(1-mix) + fine-tuned*mix')
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--bonus', type=float, default=0.0, help='length bonus per word piece (ESPnet penalty)')
    ap.add_argument('--part', default='', help="openbench dev only: 'new' = speakers added after the first 130 clips")
    ap.add_argument('--lrs3', type=int, default=-1, help='coordinator machine: LRS3 split offset (0=A, 300=B) from the '
                    'cached encoder outputs of eval/mbr_nbest.py instead of --run')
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
    if a.w == 0:  # no LM at all: take it out of the search, so its cost is saved too (output is the same as weight 0)
        for d in (bs.scorers, bs.full_scorers):
            d.pop('lm', None)
    bs.weights['length_bonus'] = a.bonus
    if a.bonus:  # ESPnet drops weight-0 scorers when the search is built: register the bonus again
        from espnet.nets.scorers.length_bonus import LengthBonus
        lb = LengthBonus(len(rec.token_list)); bs.scorers['length_bonus'] = lb; bs.full_scorers['length_bonus'] = lb
    if a.lrs3 >= 0:
        refs = [json.loads(l)['ref'].strip() for l in open(f'/home/user/data/usr/nbest_prod_{a.lrs3}_200.jsonl')]
        cache = torch.load(f'/home/user/data/enc2_cache_{a.lrs3}_200.pt', mmap=True)
        rows = [dict(name=f'lrs3_{a.lrs3 + k}', ref=r, e=(cache['e1'][k], cache['e2'][k])) for k, r in enumerate(refs)]
    else:
        rows = [json.loads(l) for l in open(a.run + '.jsonl')]
    if a.part:
        from eval.openbench import meta, only
        m = {c['id']: c for c in meta('dev')}
        keep = {r['id'] for r in only([dict(id=i, speaker=c['speaker']) for i, c in m.items()], a.part)}
        if a.part == 'first':  # only() gives the first 130 clips themselves for 'first'
            keep = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'openbench', 'dev_first130.txt')).read().split())
        rows = [r for r in rows if r['name'] in keep]
    if a.limit: rows = rows[:a.limit]
    done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, 'a') as f, torch.no_grad():
        for r in rows:
            if r['name'] in done: continue
            if 'e' in r:
                e1, e2 = r['e'][0].float().clone(), r['e'][1].float().clone()
            else:
                enc = torch.load(f'{a.run}_enc/{r["name"]}.pt'); e1, e2 = enc['e1'].float(), enc['e2'].float()
            t = time.time(); rec._set_second(e2); hs = hyps_of(rec, bs(e1))[:10]; t = time.time() - t
            f.write(json.dumps(dict(id=r['name'], ref=r['ref'], nbest=[dict(text=h['text'], score=h['score']) for h in hs], sec=round(t, 3))) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
