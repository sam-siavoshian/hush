"""Arms 1, A, B and B1 of the sealed sitting (docs/research/r6_openbench_sealed_plan.md): r6/opentrain's c25, trained again here, without and with FLARE Large.
Run it in a checkout of main at 1dde5ae, where Hush can load both:

  cd CHECKOUT; OT=... python .../eval/r6_openbench_arms.py LIST.jsonl CROPS OUT.json WEIGHTS.pt ARM [ARM ...] [--first N]

Same settings as eval/r6_flare_sealed.py: 32-bit, 4 threads, beam 20, language model 0.15 (arm 1: 0.3), FLARE's weight 0.9, 10 sentences from each side. OUT: wrong
words per clip and arm, no text. Resumable. Hush carries on when an optional model or weights file fails; here that ends the run instead."""
import os, sys, json
sys.path.insert(0, os.getcwd())
import numpy as np

ARMS = dict(before=(2, False, False),                  # 1: Hush before this round, language model 0.3
            both_flare=(2, False, True),               # FLARE's second reading; only to check this checkout against r6/flare's own on dev
            trained=(2, True, False),                  # A
            trained_flare=(2, True, True),             # B, against both_flare: the same two Hush models
            trained_main_flare=(1, True, True))        # B1: the same with the main model alone, against FLARE's reading that counts


def recognizer(arm, weights):
    from hush.ensemble import SECOND_MODEL
    from hush.flare_get import FINGERPRINT, fingerprint, get
    from hush.flare_vote import KEEP, WEIGHT, FlareVoter
    from hush.recognizer import Recognizer
    models, trained, flare = ARMS[arm]; f = None; lm = 0.3 if arm == 'before' else 0.15
    if flare: p = get('large'); assert fingerprint(p) == FINGERPRINT['large'] and (KEEP, WEIGHT) == (10, 0.9); f = FlareVoter(p)
    r = Recognizer(beam=20, second_model=SECOND_MODEL if models == 2 else None, quantize=False, flare=f, lm_weight=lm, base_adapter=weights if trained else None)
    def sound():
        return r.cfg['lm_weight'] == lm and r.voting == (models == 2) and (r.flare is not None and r.flare.active) == flare and sorted(r._published) == (['main', 'second'][:models] if trained else [])
    assert sound(), f'{arm}: not the fixed settings: {r.cfg}, {r.voting}, {r.flare}, {r.base}'
    def read(x):
        out = r(x, nbest=10)
        if not sound(): raise SystemExit(f'{arm}: a model stopped voting; this clip and all after it are not counted')
        return out
    return read


def main(path, crops, out, weights, *arms):
    import torch; torch.set_num_threads(4)
    from eval.openbench import edits, normalize
    n = int(arms[arms.index('--first') + 1]) if '--first' in arms else None; arms = arms[:arms.index('--first')] if n else arms
    C = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()][:n]; ref = {c['id']: normalize(c['text']) for c in C}
    if any(not os.path.exists(f'{crops}/{i}.npy') for i in ref): raise SystemExit('clips are missing; nothing was read')
    R = json.load(open(out)) if os.path.exists(out) else {}; R['words'] = {i: len(t.split()) for i, t in ref.items()}
    for arm in arms:
        todo = [i for i in ref if i not in R.setdefault(arm, {})]; read = recognizer(arm, weights) if todo else None
        for k, i in enumerate(todo, 1):
            best = read(np.load(f'{crops}/{i}.npy')); R[arm][i] = edits(ref[i], normalize(best[0]['text']) if best else '')
            json.dump(R, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
            if k % 20 == 0 or k == len(todo): print(f'{arm}: {k} of {len(todo)} clips read', flush=True)
        read = None


if __name__ == '__main__': main(*sys.argv[1:])
