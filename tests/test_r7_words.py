import numpy as np, pytest
from eval import r7_words as W
def invented(sight, lean=1., control=1.8, n=900, seed=0, language=1.2, people=120):
    """d with a foreign video = the reader's language; language knows the truth (as in real speech). own = lean x language + what is seen."""
    g = np.random.default_rng(seed); R = []; who = g.normal(size=people)
    for where in ('start', 'end'):
        for kind, places, see, m in (('voicing', ('lips', 'tip', 'back'), sight, n), ('control', ('BD', 'PT'), control, 400), ('small', ('tip',), sight, 200)):
            for _ in range(m):
                p, y = int(g.integers(people)), int(g.random() < .55); t = 2 * y - 1; l = language * t + 2 * g.normal(); f = l + .8 * g.normal(size=8); e = lambda q: q * t + g.normal() + .2 * who[p]
                R.append(dict(person=str(p), where=where, place=str(g.choice(places)), kind=kind, truth=y, own=lean * l + e(see), foreign=list(f), hidden=lean * l + e(0) if kind == 'voicing' else np.nan, clear=g.random() < .2))
    return R
quiet = lambda *a: None
@pytest.fixture(autouse=True)
def fewer_draws(monkeypatch):
    f = W.auc; monkeypatch.setattr(W, 'auc', lambda *a, **k: f(*a, **{'draws': 200, **k}))
def test_planted_answer_is_found():
    R = invented(.4); a = W.auc([r for r in R if r['kind'] == 'voicing' and r['where'] == 'start'], W.own, W.mean8); assert 64 < a[0] < 76 and a[1] > 55
    assert W.verdict(R, quiet) == dict(start='yes', end='yes')
def test_pure_language_leak():
    """a reader that sees nothing but leans on language 1.6 times as much with the right video"""
    V = [r for r in invented(0., lean=1.6) if r['kind'] == 'voicing' and r['where'] == 'start']; assert W.auc(V, W.own, W.mean8, adjust=False)[1] > 60; a = W.auc(V, W.own, W.mean8); assert a[1] < 50 < a[2]
def test_rarely_yes_without_sight():
    yes = [v == 'yes' for s in range(12) for v in W.verdict(invented(0., lean=1.4, seed=s, n=500), quiet).values()]; assert sum(yes) <= 3
def test_blind_reader_is_void(): assert set(W.verdict(invented(.4, control=.3), quiet).values()) == {'void'}
def test_auc_against_counting():
    g = np.random.default_rng(1); R = [dict(person=str(i % 7), place='lips', truth=int(g.random() < .5), own=float(g.integers(5)), foreign=[0.] * 8) for i in range(60)]; a = W.auc(R, W.own, W.mean8, adjust=False, draws=20)[0]
    x, y = ([r['own'] for r in R if r['truth'] == t] for t in (0, 1)); assert abs(a - 100 * np.mean([(q > p) + .5 * (q == p) for p in x for q in y])) < 1e-9
def test_word_is_hidden_and_placed():
    w = [['So,', .1], ['um', .3], ['the', .8], ['bill', 1.], ['came', 1.4]]; assert W.span('SO THE BILL CAME', w, 2, 100) == (22, 38) and W.span('SO THE PILE CAME', w, 2, 100) is None
    x = np.arange(50)[:, None, None] * np.ones((50, 2, 2)); y = W.hidden(x, (10, 14)); assert (y[10:14] == 9).all() and (y[14:] == x[14:]).all() and x[10, 0, 0] == 10
def test_items():
    pytest.importorskip('cmudict'); pytest.importorskip('wordfreq'); t = {(i, c, w, k, y) for i, c, w, p, k, y in W.items('THE BILL WAS BIG')}; assert (1, 'pill', 'start', 'voicing', 0) in t and (3, 'pig', 'start', 'voicing', 0) in t and (3, 'dig', 'start', 'control', 0) in t
    ends = lambda s: [q for q in W.items(s) if q[2] == 'end' and q[4] == 'voicing' and q[0] == 1]; assert ends('PLEASE FEED THEM') and not ends('PLEASE FEED IT'); assert W.swapped('THE BILL WAS BIG', 1, 'pill') == 'THE PILL WAS BIG'
