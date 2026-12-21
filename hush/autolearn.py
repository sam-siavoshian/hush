"""Learning from normal use. Each sentence Hush types with confidence is kept as a training clip, labelled with
what Hush read, in ~/.hush/auto. If you then correct it, the clip moves to your labelled clips with the right
text instead. Training (hush.adapt) learns from these clips first and then from your labelled ones alone, but only
when its before/after check on labelled clips can run, so a bad guess can't slip a worse model in unnoticed.

Measured on 3 CREMA-D speakers (eval/selftrain.py): training on the model's own guesses for 31 clips, with no
labels, took words wrong from 18.7% to 15.6% on sentences it never trained on (only the guesses confident enough
to be typed without asking; all guesses: 15.1%, only the most confident 70%: 16.7%); correct labels gave 14.3%.
"""
import os, glob, time
import numpy as np

HOME = os.path.expanduser('~/.hush')
AUTO_DIR = os.path.join(HOME, 'auto')
AUTO_MAX = 400      # newest clips kept; older ones are deleted
MAX_FRAMES = 250    # 10 s: long multi-sentence takes are not kept


def save(crops, text, folder=AUTO_DIR, limit=AUTO_MAX):
    """Keep one clip with the text Hush typed. Returns its key (to forget it on a correction) or None."""
    text = text.strip().rstrip('.?!')
    if not text or len(crops) > MAX_FRAMES:
        return None
    os.makedirs(folder, exist_ok=True)
    k = f'auto_{int(time.time() * 1000)}'
    np.save(os.path.join(folder, k + '.npy'), crops)
    with open(os.path.join(folder, k + '.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    for old in sorted(glob.glob(os.path.join(folder, 'auto_*.txt')))[:-limit]:
        forget(os.path.basename(old)[:-4], folder)
    return k


def forget(key, folder=AUTO_DIR):
    for ext in ('.npy', '.txt'):
        try:
            os.remove(os.path.join(folder, key + ext))
        except OSError:
            pass


def count(folder=AUTO_DIR):
    return len(glob.glob(os.path.join(folder, 'auto_*.txt'))) if os.path.isdir(folder) else 0
