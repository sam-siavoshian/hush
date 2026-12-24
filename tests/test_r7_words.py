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

def clips_(n=300):
    g = np.random.default_rng(3); return [dict(id=f'c{i:03d}', n=int(g.integers(40, 200)), person=str(i % 60), split='talk', text='', words=[], tests=[(k, 'x', ('start', 'end')[g.integers(2)], ('lips', 'tip')[g.integers(2)], ('voicing', 'control', 'small')[g.integers(3)], int(g.integers(2))) for k in range(g.integers(0, 4))]) for i in range(n)]
def test_portion():
    C = clips_(); Q = W.portion(C, dict(voicing=40, control=20)); got = [(t[4], t[2]) for c in Q for t in c['tests']]
    assert {k: got.count(k) for k in set(got)} == {('voicing', 'start'): 40, ('voicing', 'end'): 40, ('control', 'start'): 20, ('control', 'end'): 20} and all(c['tests'] for c in Q)
    assert W.plan(Q) == W.plan(W.portion(C, dict(voicing=40, control=20)))
    word = {c['id'] for c in Q if any(t[4] == 'voicing' for t in c['tests'])}; full = {c['id']: c['tests'] for c in C}      # a control from another clip only when the clips already in are used up
    for where in ('start', 'end'):
        inside = [t for i in word for t in full[i] if t[4] == 'control' and t[2] == where]; took = [t for c in Q if c['id'] in word for t in c['tests'] if t[4] == 'control' and t[2] == where]; assert len(took) == min(20, len(inside))
def test_rows_belong_to_their_words(tmp_path, monkeypatch):
    """every score carries its own address; a file for other words, or an unfinished one, is refused"""
    import json; monkeypatch.setattr(W, 'OT', str(tmp_path)); C = W.portion(clips_(), dict(voicing=40, control=20)); F = W.foreigners(C); p = tmp_path / 'r7_words_flare.jsonl'; code = lambda j, i, n: j * 1e6 + i * 10 + n
    L = [json.dumps(dict(plan=W.plan(C), video=C[j]['id'], hidden={}, d={C[i]['id']: dict(flare=[code(j, i, n) for n in range(len(C[i]['tests']))]) for i in F if j == i or j in F[i]})) for j in range(len(C))]; p.write_text('\n'.join(L))
    R = W.rows(C, 'flare', 'flare'); want = [(code(i, i, n), [code(j, i, n) for j in F[i]], t[5], t[2]) for i in F for n, t in enumerate(C[i]['tests'])]; assert [(r['own'], r['foreign'], r['truth'], r['where']) for r in R] == want
    with pytest.raises(SystemExit): W.rows(W.portion(clips_(), dict(voicing=30, control=20)), 'flare', 'flare')
    p.write_text('\n'.join(L[:-5]))
    with pytest.raises(SystemExit): W.rows(C, 'flare', 'flare')

def blind_or_not(sight, foreign_noise=4., own=1., hid=1., n=800, seed=0, reread=.7):
    """language knows the word; foreign videos show it only noisily; the hidden word changes how much the reader leans on language (own, hid)"""
    g = np.random.default_rng(seed); R = []
    for _ in range(n):
        y = int(g.random() < .5); t = 2 * y - 1; l = 4 * t + 3 * g.normal(); c = g.normal(); shared = foreign_noise * g.normal()
        R.append(dict(person=str(g.integers(320)), where='start', place='lips', kind='voicing', truth=y, own=own * l + sight * t + c + reread * g.normal(), foreign=list(l + shared + foreign_noise * g.normal(size=8)), hidden=hid * l + c + reread * g.normal(), clear=False))
    return R
def test_first_correction_makes_language_look_like_sight():
    """why the first table was void: with noisy foreign videos the correction itself orders the words of a blind reader"""
    R = blind_or_not(0.); assert W.auc(R, W.own, W.mean8)[0] > 85 and abs(W.auc(R, W.own, W.mean8, adjust=False)[0] - 50) < 6
@pytest.mark.parametrize('own,hid', [(1., 1.), (1.3, 1.), (1., 1.3)])
def test_paired_is_fair_to_a_blind_reader(own, hid):
    a = W.paired(blind_or_not(0., own=own, hid=hid, n=20000), draws=100)[0]; assert abs(a[0] - 50) < 2 and a[1] < 50 < a[2]      # 150 runs of 800 words: mean 49.6 to 49.7, wrong yes in 4 to 5 of 100 (97.5% interval, 100 draws)
def test_paired_finds_sight():
    for own, hid in ((1., 1.), (1.3, 1.), (1., 1.3)): assert W.paired(blind_or_not(.8, own=own, hid=hid), draws=200)[0][1] > 55

def test_words_spoken_both_ways():
    C = [dict(text=t, tests=[(1, p, 'start', 'lips', 'voicing', y)]) for t, p, y in (('THE BILL', 'pill', 0), ('A BILL', 'pill', 0), ('THE PILL', 'bill', 1), ('THE PIG', 'big', 1))]
    assert W.bothways(C) == {('voicing', 'start', 'lips'): [(2, 1)]}
def test_second_look_is_no_proof():
    """a reader that sees nothing of the voicing passes it, with the slope of the real table"""
    from eval.r7_scout_second_toy import make
    a = W.paired(make('flattens', 0), level=.975, draws=200); assert a[0][1] > 60 and -.3 < a[2][0] < -.1
