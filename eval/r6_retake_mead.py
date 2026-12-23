"""One command for the coordinator's machine: the retake study on MEAD (six speakers, the same sentence at three
intensities). Needs what eval/voice_*.py left there: /home/user/data/mead/<actor>/*.mp4, mead_crops/<actor>/*.npy and
voice/truth.json (or the transcripts mead/<actor>.json).

  python eval/r6_retake_mead.py --procs 4              # everything: pick, crop, encode, decode, report; resumable
  python eval/r6_retake_mead.py --procs 4 --per 15     # a quicker first look (15 sentences per speaker, default 50)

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


def pick(actors, per):
    T, out = true_text(), []
    for a in actors:
        by, text = collections.defaultdict(list), {}
        for f in sorted(glob.glob(f'{MEAD}/{a}/*.mp4')):
            k = os.path.basename(f)[:-4]; m = re.match(r'[MW]\d+_(\w+?)_level_(\d)_.*_(\d+)$', k)
            if not m: continue
            key = (m[1], m[3]); by[key].append(k)
            if k in T: text[key] = T[k]
        have = collections.defaultdict(list)
        for key, ks in by.items():
            if key in text and len(ks) >= 2: have[text[key]].append(key)
        rng = random.Random('mead' + a); texts = sorted(have); rng.shuffle(texts)
        for t in texts[:per]:                     # each sentence once per speaker, from one emotion
            key = rng.choice([k for k in sorted(have[t]) if len(by[k]) == max(len(by[x]) for x in have[t])])
            ks = sorted(by[key]); rng.shuffle(ks)
            out.append(dict(id=f'{a}_{key[0]}_{key[1]}', person=a, sentence=t[:40], ref=t, takes=ks[:3]))
    return out


def prepare(part, procs):
    import cv2
    from eval.e2e_cremad import HushPipeline
    from eval.selfadapt_lib import _mmap_load
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(1); cv2.setNumThreads(1); _mmap_load()
    rec = Recognizer(beam=5, second_model=SECOND_MODEL); rec.beam_search = rec.model.decoder = rec.model2.decoder = None
    hp = HushPipeline(); clips = [t for g in json.load(open(f'{SET}/picked.json')) for t in g['takes']]
    for k in clips[part::procs]:
        p = f'{SET}/{k}'; a = k.split('_')[0]; src = f'{CROPS}/{a}/{k}.npy'
        if os.path.exists(p + '.pt') or os.path.exists(p + '.none'): continue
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
    a = ap.parse_args()
    if a.part >= 0:
        prepare(a.part, a.procs); sys.exit()
    os.makedirs(SET, exist_ok=True); g = pick(a.actors.split(','), a.per); json.dump(g, open(f'{SET}/picked.json', 'w'))
    print(len(g), 'groups,', sum(len(x['takes']) for x in g), 'clips', flush=True)
    ps = [subprocess.Popen([sys.executable, __file__, '--part', str(i), '--procs', str(a.procs)]) for i in range(a.procs)]
    if any(p.wait() for p in ps): sys.exit('preparing clips failed; run the same command again to resume')
    for x in g: x['takes'] = [t for t in x['takes'] if os.path.exists(f'{SET}/{t}.pt')]
    json.dump([x for x in g if len(x['takes']) >= 2], open(f'{SET}/manifest.json', 'w'))
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, f'{here}/r6_retake_eval.py', 'mead', '--procs', str(a.procs), '--arms', a.arms], check=True)
    subprocess.run([sys.executable, f'{here}/r6_retake_stats.py', 'mead', '--half', 'all'], check=True)
