import numpy as np
from eval.r7_lip_timing import cross, measure, order, learned
def mouth(closed, rise, opened, rate=25, phase=0.):
    """gap: open 0.2 before, shut for `closed`, opens over `rise`, stays open, shuts again; levels crossed half way"""
    t = np.arange(phase / rate, 2, 1 / rate); k = 1 - closed / 2 - .02; u = 1 + closed / 2 - .02
    y = np.interp(t, [0, k - .02, k + .02, u - rise / 2, u + rise / 2, u + opened - .02, u + opened + .02, 9], [.2, .2, 0, 0, .2, .2, 0, 0]); return np.c_[t, y, y, y]
def test_known_times():
    for c, o in ((.1, .2), (.16, .3)):
        q = [measure(mouth(c, .08, o, 100, p), 1.1) for p in (0, .3, .7)]; assert all(abs(x['closed'] - c) < .012 and abs(x['open'] - o) < .012 and abs(x['rise'] - .048) < .012 for x in q)
def test_cross_both_ways():
    t = np.arange(5.); y = np.array([1, 0, 0, 1, 1.]); assert cross(t, y, .5, 1, -1) == .5 and cross(t, y, .5, 2, 1) == 2.5 and cross(t, y, 2, 2, 1) is None
def test_statistic():
    g = np.random.default_rng(0); R = [dict(spk=f's{i % 20}', letter='bp'[i // 20 % 2], voice='p', code='bbabxx') for i in range(400)]; y = np.array([r['letter'] == 'p' for r in R])
    assert float(order(R, y + 0., 'bp').split()[0]) == 100 and abs(float(order(R, g.normal(size=400), 'bp').split()[0]) - 50) < 8
    assert float(order(R, learned(R, np.c_[y + g.normal(size=400), g.normal(size=400)], 'bp', 1.), 'bp').split()[0]) > 68 and abs(float(order(R, learned(R, g.normal(size=(400, 3)), 'bp', 1.), 'bp').split()[0]) - 50) < 9
