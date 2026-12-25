"""Round 8, sceptic: how the gate and the verdict of r8_norm.md behave on invented differences of 54 people. No reading.
Spread of one person's difference between two trainings with one seed: 5 to 12 points by the plan's own words; 'fixed' = the part that three seeds do not average away (clips drawn, real differences of gain)."""
import numpy as np
g = np.random.default_rng(0); N = 54; D = 4000
print('GATE as written: open only if words wrong AND loss are both ahead, one seed, no interval. Loss agrees with words wrong at r = 0.5 to 0.8')
for sd in (6, 9):
    for true in (1., 0., -.5, -1.9):
        out = []
        for r in (.5, .8):
            e = g.multivariate_normal([0, 0], [[1, r], [r, 1]], D) * sd / N ** .5; out.append(100 * np.mean((e + true < 0).all(1)))
        lone = 100 * np.mean(true + g.normal(size=D) * sd / N ** .5 - 1.96 * sd / N ** .5 > 0)
        print(f'  person spread {sd}, true difference after a tenth {true:+.1f}: opens {out[0]:.0f} to {out[1]:.0f}%;  closed only if wholly WORSE (interval above 0): stops {lone:.0f}%')
print('POWER of MAIN alone (whole interval below 0), three seeds averaged')
for one, fixed in ((6, 2), (9, 3), (12, 4)):
    s = (one ** 2 / 3 + fixed ** 2) ** .5; h = 1.96 * s / N ** .5
    print(f'  one seed {one}, fixed {fixed}: spread {s:.1f}, half an interval {h:.1f}; found at a true gain of 1 / 2 / 3 points: ' + ' / '.join(f'{100 * np.mean(-t + g.normal(size=D) * s / N ** .5 + h < 0):.0f}%' for t in (1, 2, 3)))
