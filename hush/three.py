"""--three-models: both Hush models and FLARE vote together (off by default, experimental).

--flare alone puts FLARE in the second model's place. Here the second model stays as well. On four webcam speakers, each with 20 clips of training
from the same recording, all three trained read 29.3% of the words wrong, the main model and FLARE 31.4%, both Hush models 34.7%
(docs/research/r6_flare.md, "All three trained"). It takes about 2 GB more memory and longer to read.

Who may vote beside whom: untrained models may vote together, and models trained on the same person may. Never a trained one beside an untrained
one: that read worse, with FLARE (36.3 against 34.8% of words wrong) and with Hush's second model (15.1 against 14.3%)."""
import json
import os
import torch

READING = 7.5   # GB that must be free before the three are loaded (measured: 6.5 in use, 7.4 at the peak, with a personal model)
SECOND = 3.0    # GB that must be free to load the second model into a running app beside the other two
TRAINING = 10.0 # GB that must be free before training starts (measured: 9.0 at the peak, 20 clips of up to 8 seconds)
# After training, all three are kept unless another version has this much less of the words wrong on the set-aside clips. Those are few (6 to 21), so a
# word or two would decide; the comparison on four people (167 clips, all three best for each of them) is the better evidence.
MARGIN = 0.03
PARTS = ('main', 'second', 'flare')
TRAIN = 'python -m hush.train --fit --three-models'


def imply(ap, a):
    """What --three-models means for the other options. Used by hush.app and hush.adapt."""
    if a.three_models:
        if getattr(a, 'single_model', False) or getattr(a, 'ensemble', True) is False:
            ap.error('--three-models reads with both Hush models and FLARE: leave out --single-model')
        a.flare = a.flare or 'auto'
    return a


def parts(path):
    """Which models a personal file was trained for, e.g. {'main', 'flare'}; None if there is no readable file."""
    try:
        sd = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        return {k for k in PARTS if sd.get(k)} if isinstance(sd.get('main'), dict) else {'main'}
    except Exception:
        return None


def noted(path, key):
    """What the last training wrote down about a model it left out ('second_out', 'flare_out')."""
    try:
        with open(os.path.join(os.path.dirname(path), 'training_report.json')) as f: return json.load(f).get(key)
    except Exception:
        return None


def plan(adapter):
    """At the start of the app -> (load the second model, load FLARE, one line that says why if not all three)."""
    from hush.flare_vote import free_memory
    have = parts(adapter)
    if have is not None and 'flare' not in have:
        both, why = 'second' in have, noted(adapter, 'flare_out')
        why = f'the last training left FLARE out: {why}' if why else f'and FLARE beside it, not trained on you, would read worse. To train all three: {TRAIN}'
        return both, False, f'--three-models waits: your personal model was made for {"both Hush models" if both else "the main Hush model"}, {why}'
    if have is not None and 'second' not in have:
        why = noted(adapter, 'second_out')
        why = f'the last training left the second one out: {why}' if why else f'and the second one beside them, not trained on you, may read worse. To train all three: {TRAIN}'
        return False, True, f'--three-models waits: your personal model was made for the main Hush model and FLARE, {why}'
    free = free_memory()
    if free is not None and free < READING:
        return False, True, f'--three-models needs {READING} GB of free memory, there is {free:.1f} GB: the main Hush model and FLARE read without the second one. Close other programs and start Hush again for all three.'
    return True, True, ''


def room_for_second():
    from hush.flare_vote import free_memory
    free = free_memory()
    if free is None or free >= SECOND: return True
    print(f'The second model waits: it needs {SECOND:.0f} GB of free memory, there is {free:.1f} GB. Start Hush again for all three.'); return False


def who(rec):
    """One line: which models vote now."""
    flare = rec.flare is not None and rec.flare.active
    s = {(True, True): 'both Hush models and FLARE', (False, True): 'the main Hush model and FLARE', (True, False): 'both Hush models', (False, False): 'the main Hush model alone'}[bool(rec.voting), flare]
    return s + (', trained on you' if rec.adapter_loaded else ', as shipped')


# ---------------------------------------------------------------- training (called by hush.adapt)
def check_room():
    """Raises MemoryError if training all three would not fit. Called before anything is loaded."""
    from hush.flare_vote import free_memory
    free = free_memory()
    if free is not None and free < TRAINING:
        raise MemoryError(f'training all three models needs {TRAINING:.0f} GB of free memory, there is {free:.1f} GB')


def train(a, pairs, first, fit, check=None):
    """Trains both Hush models, gives their memory back, then trains FLARE alone, then puts all three together. Each part is trained once.
    -> (the personal parts, a recognizer with all three in place, {'both', 'three', 'pair': check(recognizer)} if there is a check).
    Raises adapt.FlareUntrained with the two Hush parts if FLARE's training fails."""
    from hush import adapt
    from hush.ensemble import SECOND_MODEL
    from hush.flare_vote import give_back, open_voter
    from hush.webcam_base import shipped
    make = lambda voter=None: adapt.Recognizer(device='cpu', beam=10, second_model=SECOND_MODEL, flare=voter, base_adapter=shipped()); res = {}
    give_back()          # what the caller has just let go of: the three untrained models
    rec = make(); have = dict(adapt.train_models(a, rec, pairs, first, fit))
    if check: res['both'] = check(rec)
    del rec; give_back()
    voter = open_voter(a.flare)
    try:
        if voter is None: raise RuntimeError('FLARE could not be loaded again after Hush was trained')
        print('FLARE', flush=True); have['flare'] = voter.learn(pairs, first, fit.get('seed', 0))
    except Exception as e:
        voter = None; raise adapt.FlareUntrained(str(e) or type(e).__name__, have=have) from None
    rec = make(voter); adapt.adapt_models(rec, [], have=have)          # nothing left to train: this puts the parts in place
    if check:
        res['three'] = check(rec); rec._set_voting(False)
        res['pair'] = check(rec); rec._set_voting(True)
    return have, rec, res


def best(res):
    """All three, unless another version is better by MARGIN or more; then the better of the other two (a tie: the main model and FLARE)."""
    other = min(('pair', 'both'), key=lambda k: res[k])
    return other if round(res['three'] - res[other], 6) >= MARGIN else 'three'


def keep(have, res, on='set-aside clips'):
    """-> (which version is kept, its parts, why the others are not used)."""
    name, names = best(res), dict(three='all three', pair='main model and FLARE', both='both Hush models')
    line = ', '.join(f'{names[k]} {res[k]:.1%}' for k in names) + ' of words wrong'
    print(f'  on your {on}: {line}', flush=True)
    top = min(('three', 'pair', 'both'), key=lambda k: res[k])
    if name == 'three' and top != 'three':
        print(f'  All three are kept ({res["three"]:.1%}) although {names[top]} read a little better here ({res[top]:.1%}): less than {100 * MARGIN:.0f} points on so few clips can be chance, '
              'and on four other people all three read best.', flush=True)
    why = f'on your {on} fewer words were wrong without it ({line}). Training again with more clips may change that'
    return name, {k: v for k, v in have.items() if k in dict(three=PARTS, pair=('main', 'flare'), both=('main', 'second'))[name]}, why
