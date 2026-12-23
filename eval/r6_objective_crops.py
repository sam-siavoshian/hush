"""Does the mouth crop stay on the mouth? In clips where the picture is cut or the tracker loses the face, the crop can show
something else for part of the sentence. Lists the clips whose mouth centre jumps by more than one mouth width between two
frames that both have landmarks (eval/cohort.py's face files).
  python eval/r6_objective_crops.py S02 S03 S04 S06"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np


def jump(lm):
    """Largest step of the mouth centre between neighbouring frames, in mouth widths. lm: (frames, 68, 2), NaN = no face."""
    lm = lm[~np.isnan(lm).any((1, 2))]
    if len(lm) < 2: return 0.0
    width = np.median(np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1))
    return float(np.linalg.norm(np.diff(lm[:, 48:68].mean(1), axis=0), axis=1).max() / max(width, 1.0))


if __name__ == '__main__':
    from eval import cohort as C
    for s in sys.argv[1:]:
        for w in C.SPLITS:
            cl = C.clips(s, w); d = {c['name']: jump(np.load(C.face_path(c['name']))['landmarks']) for c in cl}
            bad = {k: round(v, 1) for k, v in d.items() if v > 1}
            print(s, w, f'{len(bad)} of {len(cl)} clips jump', bad or '')
