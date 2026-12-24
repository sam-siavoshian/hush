"""Mixing clear clips into the webcam batches (eval/r6_opentrain_train.py), without data or models."""
import os, re
import numpy as np


def _mix():
    s = open(os.path.join(os.path.dirname(__file__), '..', 'eval', 'r6_opentrain_train.py'), encoding='utf-8').read()
    ns = {}; exec(re.search(r'^def mix\(.*?(?=^def )', s, re.S | re.M).group(0), ns); return ns['mix']


def test_share_holds_from_the_start_and_webcam_order_is_kept():
    web = [[i * 6 + j for j in range(6)] for i in range(200)]; clear = [[10000 + i * 4 + j for j in range(4)] for i in range(10)]
    for share in (.25, .5):
        out = _mix()(web, list(clear), share, np.random.default_rng(0)); assert [b for b in out if b[0] < 10000] == web
        for n in (40, len(out)):
            c = [i >= 10000 for b in out[:n] for i in b]; assert abs(np.mean(c) - share) < .04


def test_no_clear_clips_changes_nothing():
    assert _mix()([[1], [2]], [], .25, np.random.default_rng(0)) == [[1], [2]]
