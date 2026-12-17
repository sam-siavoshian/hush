import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import numpy as np
from hush import autolearn
from hush.adapt import load_pairs


def test_save_forget_and_limit(tmp_path):
    d = str(tmp_path)
    clip = np.zeros((40, 96, 96), np.uint8)
    keys = []
    for i in range(5):
        keys.append(autolearn.save(clip, f'Sentence number {i}.', folder=d, limit=3)); time.sleep(0.002)
    assert autolearn.count(d) == 3
    pairs = load_pairs(d)
    assert [t for _, t in pairs] == ['Sentence number 2', 'Sentence number 3', 'Sentence number 4']
    autolearn.forget(keys[-1], d)
    assert autolearn.count(d) == 2 and not os.path.exists(os.path.join(d, keys[-1] + '.npy'))


def test_skips_long_and_empty(tmp_path):
    d = str(tmp_path)
    assert autolearn.save(np.zeros((autolearn.MAX_FRAMES + 1, 96, 96), np.uint8), 'Too long', folder=d) is None
    assert autolearn.save(np.zeros((40, 96, 96), np.uint8), '  .', folder=d) is None
    assert autolearn.count(d) == 0
