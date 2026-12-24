"""eval/r7_voicing.py: balanced plan, no take ever lost, resuming, and the counting rule on invented scores with a known answer. No data, camera or models."""
import collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import r7_voicing as V


def test_no_word_gives_the_letter_away_and_every_stop_is_balanced():
    P = V.make_plan(); assert len(P) == 160 and P == V.make_plan()
    for w in V.WAYS:
        S = [s for s in P if s['mode'] == w]; assert len(S) == 80 == len({s['i'] for s in S})
        for k in (0, 1, 2, 4, 5):
            c = collections.Counter((s['words'][3], s['words'][k]) for s in S); assert len(set(c.values())) == 1, (k, c)
    for b in range(0, 160, 16):
        assert collections.Counter((s['words'][3], s['mode']) for s in P[b:b + 16]) == {(l, w): 2 for l in 'BPDT' for w in V.WAYS}
    assert [P[i]['mode'] for i in (0, 8, 16, 24)] == ['aloud', 'silent', 'silent', 'aloud'] and all('BY' not in s['words'] for s in P)


def fill(d, n=80):
    for s in V.load_plan(str(d)):
        if s['i'] < n: V.keep(str(d), s, np.full((30, 96, 96), s['i'], np.uint8))


def test_a_take_done_again_keeps_the_old_one(tmp_path):
    d = str(tmp_path); s = V.load_plan(d)[0]
    for k in range(3): V.keep(d, s, np.full((30, 96, 96), k, np.uint8))
    assert np.load(V.clip(d, s))[0, 0, 0] == 2 and sorted(np.load(f'{tmp_path}/000_aloud.old{k}.npy')[0, 0, 0] for k in (1, 2)) == [0, 1]
    V.set_aside(V.clip(d, s)); assert V.recorded(d) == {} and len([f for f in os.listdir(d) if f.endswith('.npy')]) == 3


def invented(L, aloud, silent, open_=6., bias=0., seed=0):
    """A reader that sees voicing with strength aloud / silent, place of the lips with strength open_, and has a taste for some sentences (language), which the foreign videos must take out."""
    rng = np.random.default_rng(seed); see = {}; now = [None]
    def make():
        def enc(x): now[0] = int(x[0, 0, 0]), len(x); return now[0]
        def say(e, texts):
            i, n = e; m = 'aloud' if n == 30 else 'silent'; k = dict(aloud=aloud, silent=silent)[m]
            if e not in see: see[e] = rng.normal(0, 1), rng.normal(0, 1)
            v = k * (L[i] in 'PT') + see[e][0]; o = open_ * (L[i] in 'DT') + see[e][1]
            return [dict(toy=(l in 'PT') * (v + bias * (len(t.split()[1]) % 3)) + (l in 'DT') * o) for t in texts for l in [t.split()[3]]]
        return enc, say
    return [('toy', make)]


def session(tmp_path, **k):
    k = dict(k)
    d = str(tmp_path); L = {}
    for s in V.load_plan(d): L[s['i']] = s['words'][3]; V.keep(d, s, np.full((30 if s['mode'] == 'aloud' else 31, 96, 96), s['i'], np.uint8))
    R = V.score(d, invented(L, **k))['toy']; return d, L, R, V.shares(R, L, V.VOICING), V.shares(R, L, V.OPEN)


def test_known_answers_come_out(tmp_path):
    for n, (k, start) in enumerate(((dict(aloud=2., silent=2.), 'IT SURVIVES'), (dict(aloud=2., silent=0., seed=6), 'PRACTICALLY GONE'), (dict(aloud=0., silent=0., seed=1), 'NO ANSWER: even aloud'), (dict(aloud=2., silent=2., open_=0.), 'NO ANSWER: mouthed'))):
        (tmp_path / str(n)).mkdir(); _, L, R, v, o = session(tmp_path / str(n), bias=5., **k); assert V.verdict(v, o).startswith(start), (k, V.interval(v['silent', 'video']), V.verdict(v, o))
    assert abs(V.interval(v['aloud', 'nothing'])[0] - .5) < .2


def test_scores_are_kept_and_a_new_take_is_scored_again(tmp_path):
    d, L, R, *_ = session(tmp_path, aloud=2., silent=0.); boom = [('toy', lambda: (_ for _ in ()).throw(AssertionError('scored again')))]
    assert V.score(d, boom)['toy'] == R
    s = V.load_plan(d)[0]; V.keep(d, s, np.full((30, 96, 96), s['i'], np.uint8)); os.utime(V.clip(d, s), (1, 1)); seen = []
    V.score(d, [('toy', lambda: (lambda x: seen.append(x[0, 0, 0]), lambda e, t: [dict(toy=0.)] * len(t)))]); assert len(seen) == 1
