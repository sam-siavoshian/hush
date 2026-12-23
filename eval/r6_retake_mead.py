"""One command for the coordinator's machine: the retake study on MEAD (six speakers, the same sentence at three
intensities). Needs what eval/voice_*.py left there: /home/user/data/mead/<actor>/*.mp4, mead_crops/<actor>/*.npy and
voice/truth.json (or the transcripts mead/<actor>.json).

  python eval/r6_retake_mead.py --procs 4              # everything: pick, crop, encode, decode, report; resumable
  python eval/r6_retake_mead.py --procs 4 --per 15     # a quicker first look (15 sentences per speaker, default 50)

  python eval/r6_retake_mead.py --procs 4 --adapter c150   # the same after personal training (eval/voice_train.py)

With --adapter NAME the clips are encoded with voice/adapters/<actor>_NAME.pt (first model) and <actor>_NAME_m2.pt
(second), and only sentences of the frozen test split are used: no sentence that speaker's adapter was trained on.
Results go to the set mead_NAME. (Adapters change the encoders only, so decoding is the same as without.)

A group is one speaker, one emotion, one sentence, its takes at intensity 1-3 in random order. Settings are fixed on
CREMA-D and Lombard Grid beforehand (docs/research/r6_retake.md): nothing is chosen here. Prints numbers only; clips,
crops and transcripts stay in /home/user/data. Send back eval/r6_retake_results.log and the printed table.
"""
import re, argparse, subprocess
from r6_retake_lib import *

MEAD, CROPS, SET = '/home/user/data/mead', '/home/user/data/mead_crops', f'{OUT}/mead'
ACTORS = ['M007', 'W040', 'M005', 'M009', 'W036', 'W038']


def true_text():
    p = '/home/user/data/voice/truth.json'
    if os.path.exists(p):
        return json.load(open(p))
    from eval.adapt_many import references
    return references()


def pick(actors, per, unseen=False):
    T, out = true_text(), []
    for a in actors:
        if unseen:
            z = json.load(open(f'/home/user/data/selfadapt/splits/{a}.json')); test = {T[k] for k in z['test'] if k in T}
        by, text = collections.defaultdict(list), {}
        for f in sorted(glob.glob(f'{MEAD}/{a}/*.mp4')):
            k = os.path.basename(f)[:-4]; m = re.match(r'[MW]\d+_(\w+?)_level_(\d)_.*_(\d+)$', k)
            if not m: continue
            key = (m[1], m[3]); by[key].append(k)
            if k in T: text[key] = T[k]
        have = collections.defaultdict(list)
        for key, ks in by.items():
            if key in text and len(ks) >= 2: (not unseen or text[key] in test) and have[text[key]].append(key)
        rng = random.Random('mead' + a); texts = sorted(have); rng.shuffle(texts)
        for t in texts[:per]:                     # each sentence once per speaker, from one emotion
            key = rng.choice([k for k in sorted(have[t]) if len(by[k]) == max(len(by[x]) for x in have[t])])
            ks = sorted(by[key]); rng.shuffle(ks)
            out.append(dict(id=f'{a}_{key[0]}_{key[1]}', person=a, sentence=t[:40], ref=t, takes=ks[:3]))
    return out


def personal(rec, actor, name, originals):
    """Put the actor's trained encoder weights into both models."""
    from hush.recognizer import _check, _swap_in
    d = '/home/user/data/voice/adapters'; one = torch.load(f'{d}/{actor}_{name}.pt', map_location='cpu'); p2 = f'{d}/{actor}_{name}_m2.pt'
    two = torch.load(p2, map_location='cpu') if os.path.exists(p2) else one
    for m, sd, o in ((rec.model, one['main'], originals[0]), (rec.model2, two['second'], originals[1])):
        assert all(k.startswith('encoder.') for k in sd), 'this adapter changes more than the encoder'
        _check(m, sd); _swap_in(m, sd, o)


def prepare(part, procs, adapter):
    import cv2
    from eval.e2e_cremad import HushPipeline
    from eval.selfadapt_lib import _mmap_load
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(1); cv2.setNumThreads(1); _mmap_load()
    rec = Recognizer(beam=5, second_model=SECOND_MODEL); rec.beam_search = rec.model.decoder = rec.model2.decoder = None
    hp = HushPipeline(); clips = [t for g in json.load(open(f'{SET}/picked.json')) for t in g['takes']]
    now, originals = None, ({}, {})
    for k in sorted(clips[part::procs]):          # one speaker after the other
        p = f'{SET}/{k}'; a = k.split('_')[0]; src = f'{CROPS}/{a}/{k}.npy'
        if os.path.exists(p + '.pt') or os.path.exists(p + '.none'): continue
        if adapter and a != now: personal(rec, a, adapter, originals); now = a
        if os.path.exists(src):
            c = np.load(src)
        else:                                     # as eval/voice_crop.py: the app's pipeline at 1280x720
            cap = cv2.VideoCapture(f'{MEAD}/{a}/{k}.mp4'); fps = cap.get(cv2.CAP_PROP_FPS); fr = []
            while True:
                ok, f = cap.read()
                if not ok: break
                fr.append(cv2.resize(f, (round(f.shape[1] * 720 / f.shape[0]), 720), interpolation=cv2.INTER_AREA))
            c = hp.crops(fr, fps) if fr else None
        if c is None:
            open(p + '.none', 'w').close(); continue
        np.save(p + '.npy', c); e1, e2 = rec.encode(c)
        torch.save(dict(e1=e1.half().clone(), e2=e2.half().clone()), p + '.tmp'); os.replace(p + '.tmp', p + '.pt')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--actors', default=','.join(ACTORS)); ap.add_argument('--per', type=int, default=50)
    ap.add_argument('--procs', type=int, default=4); ap.add_argument('--part', type=int, default=-1)
    ap.add_argument('--arms', default='base,joint,union,three,single,same')
    ap.add_argument('--adapter', default='')
    a = ap.parse_args()
    if a.adapter: a.arms = ','.join(x for x in a.arms.split(',') if x != 'same')   # that control encodes with the original weights
    name = 'mead' + (f'_{a.adapter}' if a.adapter else ''); SET = f'{OUT}/{name}'
    if a.part >= 0:
        prepare(a.part, a.procs, a.adapter); sys.exit()
    os.makedirs(SET, exist_ok=True); g = pick(a.actors.split(','), a.per, bool(a.adapter)); json.dump(g, open(f'{SET}/picked.json', 'w'))
    print(len(g), 'groups,', sum(len(x['takes']) for x in g), 'clips', flush=True)
    ps = [subprocess.Popen([sys.executable, __file__, '--part', str(i), '--procs', str(a.procs), '--adapter', a.adapter]) for i in range(a.procs)]
    if any(p.wait() for p in ps): sys.exit('preparing clips failed; run the same command again to resume')
    for x in g: x['takes'] = [t for t in x['takes'] if os.path.exists(f'{SET}/{t}.pt')]
    json.dump([x for x in g if len(x['takes']) >= 2], open(f'{SET}/manifest.json', 'w'))
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, f'{here}/r6_retake_eval.py', name, '--procs', str(a.procs), '--arms', a.arms], check=True)
    subprocess.run([sys.executable, f'{here}/r6_retake_stats.py', name, '--half', 'all'], check=True)
