"""FLARE's three fixed readings of a closed list of clips, for the benchmark's sealed part. Whoever keeps the list runs it; once.

  python eval/r6_flare_sealed.py LIST.jsonl CROPS OUT.json [--weights FILE] [--first N]

LIST: one clip a line with id, speaker, text and, if known, kind. CROPS: a folder with <id>.npy, the mouth crops eval/openbench.py makes ((T, 96, 96) uint8,
25 a second). OUT: wrong words and spoken words per clip for each reading. No sentence, true or read, is written or printed anywhere.
Stop it whenever you like and run the same line again: a clip that was read is not read again. A finished OUT is only scored.

Fixed since 8a30efe, nothing to choose: 32-bit, 4 threads, beam 20, language model 0.15, no vocabulary, no context, no personal model;
  today      both Hush models: what the change is measured against
  primary    Hush's main model + FLARE Large, lips only, 10 sentences from each side, vote weight 0.9, repetition guard: THE ONE THAT COUNTS
  secondary  both Hush models + FLARE: a comparison"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ARMS = ('today', 'primary', 'secondary')


def recognizer(arm, weights):
    from hush.ensemble import SECOND_MODEL
    from hush.flare_vote import KEEP, WEIGHT, FlareVoter
    from hush.recognizer import Recognizer
    r = Recognizer(beam=20, second_model=None if arm == 'primary' else SECOND_MODEL, quantize=False, flare=None if arm == 'today' else FlareVoter(weights))
    assert r.cfg['lm_weight'] == 0.15 and r.voting == (arm != 'primary') and (r.flare is None) == (arm == 'today'), f'not the fixed settings: {r.cfg}'
    assert (KEEP, WEIGHT) == (10, 0.9) and (r.flare is None or r.flare.active and (r.flare.beam, r.flare.keep, r.flare.weight) == (20, 10, 0.9))
    return r


def read(clips, crops, out, weights, make=recognizer):
    """-> {'words': {id: spoken words}, arm: {id: wrong words}}; saved after every clip."""
    from eval.openbench import edits, normalize
    ref = {c['id']: normalize(c['text']) for c in clips}; assert len(ref) == len(clips), 'an id occurs twice'
    missing = [i for i in ref if not os.path.exists(f'{crops}/{i}.npy')]
    if missing: raise SystemExit(f'{len(missing)} of {len(ref)} clips have no crops in {crops}; nothing was read')
    R = json.load(open(out)) if os.path.exists(out) else {}; R['words'] = {i: len(t.split()) for i, t in ref.items()}
    for arm in ARMS:
        todo = [i for i in ref if i not in R.setdefault(arm, {})]; r = make(arm, weights) if todo else None
        for n, i in enumerate(todo, 1):
            best = r(np.load(f'{crops}/{i}.npy'), nbest=10); R[arm][i] = edits(ref[i], normalize(best[0]['text']) if best else '')
            json.dump(R, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
            if n % 20 == 0 or n == len(todo): print(f'{arm}: {n} of {len(todo)} clips read', flush=True)
        del r
    return R


def score(clips, R):
    """The table: words wrong and the change against today, 95% intervals from drawing speakers anew."""
    from eval.openbench import boot
    out = []; kinds = sorted({c['kind'] for c in clips if c.get('kind')})
    for name, C in [('all', clips)] + [(k, [c for c in clips if c.get('kind') == k]) for k in kinds]:
        rate = lambda arm, base=None: lambda q: 100 * sum(R[arm][c['id']] - (R[base][c['id']] if base else 0) for c in q) / sum(R['words'][c['id']] for c in q)
        by = collections.defaultdict(list); [by[c['speaker']].append(c) for c in C]; out.append(f'{name}: {len(by)} speakers, {len(C)} clips, {sum(R["words"][c["id"]] for c in C)} words')
        for arm, base in (('today', None), ('primary', 'today'), ('secondary', 'today'), ('secondary', 'primary')):
            f = rate(arm); a, b = boot(C, f); s = f'  {arm:10s}{f(C):5.1f}% ({a:.1f} to {b:.1f})'
            if base:
                g = rate(arm, base); a, b = boot(C, g); v = [g(x) for x in by.values()]
                s += f'  against {base} {g(C):+.1f} ({a:+.1f} to {b:+.1f}); speakers better {sum(x < 0 for x in v)}, worse {sum(x > 0 for x in v)}, same {sum(x == 0 for x in v)}'
            out.append(s)
    return '\n'.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('list'); ap.add_argument('crops'); ap.add_argument('out'); ap.add_argument('--first', type=int, default=0, help='only the first N clips, to try it')
    ap.add_argument('--weights', default='', help='flare.pt made by python -m hush.flare_get (default: fetched from the authors if it is not there)'); a = ap.parse_args(argv)
    import torch; torch.set_num_threads(4)
    from hush.flare_get import FINGERPRINT, fingerprint, get
    weights = a.weights or get('large'); assert fingerprint(weights) == FINGERPRINT['large'], 'these are not the weights the method was fixed with'
    clips = [json.loads(l) for l in open(a.list, encoding='utf-8') if l.strip()]; clips = clips[:a.first] if a.first else clips
    print(score(clips, read(clips, a.crops, a.out, weights)))


if __name__ == '__main__': main()
