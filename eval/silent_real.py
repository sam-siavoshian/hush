"""Real silent-speech video -> the same evaluation as the simulations. Nothing here downloads anything.

Two public corpora have what the paper needs (paired voiced / silent sentences on video) but neither could be fetched
from the research sandbox (see docs/research/silent_gap.md):

  SoniSpeech (Zhang et al., Interspeech 2026, arXiv 2608.00803): ONE speaker, 9,000 open-vocabulary English sentences
    each recorded voiced and silent, laptop camera 1920x1080 30 fps. CC BY-NC 4.0. https://doi.org/10.7298/xjjr-9m85
    (9 zips of 8 GB; the download link sits behind a browser CAPTCHA, so a person has to click it).
  TaL80 (Ribeiro et al., SLT 2021, arXiv 2011.09804): 81 speakers, ~17 sentences each read aloud and silently
    (1,374 pairs), helmet-mounted lip camera, 60 fps greyscale. CC BY-NC 4.0. rsync only:
    rsync -av --include="*/" --include="*aud.mp4" --include="*sil.mp4" --include="*aud.txt" --include="*sil.txt" \
          --exclude="*" ultrasuite-rsync.inf.ed.ac.uk::tal-corpus/TaL80/core TaL80

Usage, once the files are on disk:
  1. write a manifest, one line per clip, tab-separated:  <video path> <TAB> <voiced|silent> <TAB> <text>
     (python eval/silent_real.py tal /path/to/TaL80/core > manifest.tsv   writes it for TaL: xaud/xsil shared prompts
      and aud/sil pairs; for SoniSpeech follow its README - the layout was not readable from here)
  2. python eval/silent_real.py build NAME manifest.tsv [max_per_mode]   -> /home/user/data/silent/NAME_voiced.npz, NAME_silent.npz
  3. python eval/silent_run.py --set NAME_voiced --mode beam --conds "none;flow:1.5;auto;rate:1.2"
     python eval/silent_run.py --set NAME_silent --mode beam --conds "none;flow:1.5;auto;rate:1.2"
     python eval/silent_run.py --set NAME_silent --mode beam --report --base "none|none"
The first numbers to report: unadapted WER voiced vs silent (the size of the gap on public data), then each
label-free transform on silent (does it close the gap) and on voiced (what does it cost).
"""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def tal_manifest(root):
    for spk in sorted(glob.glob(os.path.join(root, '*'))):
        for txt in sorted(glob.glob(os.path.join(spk, '*.txt'))):
            tag = os.path.basename(txt)[:-4].split('_')[-1]
            mode = {'aud': 'voiced', 'xaud': 'voiced', 'sil': 'silent', 'xsil': 'silent'}.get(tag)
            mp4 = txt[:-4] + '.mp4'
            if mode and os.path.exists(mp4):
                text = open(txt).read().splitlines()[0].strip()        # line 1: prompt; line 2: recording date
                if 3 <= len(text.split()) <= 25:
                    print(f'{mp4}\t{mode}\t{text}')


def build(name, manifest, max_per_mode=300):
    import silent_raw as R
    import silent_lib as L
    sets = dict(voiced=[], silent=[])
    for line in open(manifest):
        path, mode, text = line.rstrip('\n').split('\t')
        if len(sets[mode]) >= max_per_mode: continue
        # TaL lip video is a mouth close-up, not a face: MediaPipe will find no face there. Then the centre of the
        # frame is cropped to a square and resized to 96x96 as a fallback (crude; check a few crops by eye).
        c, p = R.video_to_crops(path)
        if c is None:
            c = fallback_crops(path)
        if c is not None:
            sets[mode].append((c, p if p is not None else c[:, :1, :2].astype('float32'), L.norm_text(text), dict(path=path)))
        print(mode, len(sets[mode]), path, flush=True)
    for mode, items in sets.items():
        if items: R.save_set(f'{name}_{mode}', items)


def fallback_crops(path, fps_out=25.0):
    import cv2, numpy as np
    from hush.roi import resample_to_25fps
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); h, w = g.shape; s = min(h, w)
        g = g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        fr.append(cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA))
    if len(fr) < 10: return None
    sel = resample_to_25fps([i / fps for i in range(len(fr))])
    return np.stack([fr[i] for i in sel])


if __name__ == '__main__':
    if sys.argv[1] == 'tal': tal_manifest(sys.argv[2])
    elif sys.argv[1] == 'build': build(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:]))
