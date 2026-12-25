"""Statistics of the test reading, and that it refuses to start before the best readers are named in a push."""
import json, os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval')]
import numpy as np, pytest
import r7_opponents_test as T


def people(shift, n=10, seed=0):
    r = np.random.default_rng(seed); return {f's{s}_{v}_c{k:05d}': float(r.random() < 0.3 + 0.02 * s + shift) for s in range(1, n + 1) for k in range(15) for v in 'pl'}


def test_a_real_difference_and_none():
    a, b = people(0.3), people(0., seed=1); x = T.compare(a, b, 2000); assert x['low'] > 0 and x['p'] < 0.05 and x['mean'] == pytest.approx(np.mean(list(x['people'].values())))
    assert T.compare(a, a, 500) == dict(mean=0., low=0., high=0., people={f's{s}': 0. for s in range(1, 11)}, p=1.)


def test_interval_covers():
    hit = 0
    for k in range(60):
        r = np.random.default_rng(k); m = r.normal(0, .1, 10); a = {f's{s}_{v}_c{q}': float(m[s] + r.normal(0, .3)) for s in range(10) for q in range(15) for v in 'pl'}; x = T.compare(a, n=400, seed=k); hit += x['low'] <= 0 <= x['high']
    assert hit >= 48                                                                              # somewhat under 95%, as the plan says: ten people


def test_average_over_turns(): assert T.average([{'s1_p_a': 1., 's1_p_b': 0.}, {'s1_p_a': 0.}]) == {'s1_p_a': .5, 's1_p_b': 0.}


def test_gate_is_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(T, 'NAMED', 'docs/research/not_there.json')
    with pytest.raises(SystemExit): T.gate(fetch=False)


def test_report_finds_what_was_planted(tmp_path, monkeypatch, capsys):
    """Made-up readings: planting costs the plain whole view 30 points on the preposition, the named reader 10, the short view nothing."""
    import json
    r = np.random.default_rng(0); ids = [f's{s}_{v}_c{k:03d}' for s in range(8) for k in range(40) for v in 'pl']; cost = dict(whole_plain=.3, whole_prior=.1, whole_balanced=.2, short7_plain=0, short7_prior=0, short7_balanced=0, hb=.1)
    def put(name, p, ways=('+0.00', '-1.00', 'link', 'without link')):
        read = {w: [[1., 0, 0, int(r.random() < p), 0, 0, 0] for _ in ids] for w in ways}; json.dump(dict(person=ids[0].split('_')[0], ids=ids, broken=[int(k % 4 > 0) for k in range(len(ids))], read=read), open(tmp_path / f'{name}.json', 'w'))
    for v, c in cost.items():
        for q in ('none', 0.5, 0.9, 1.0):
            if v.endswith('balanced') and q == 1.0: continue
            for t in range(4):
                for e in ('', '_seed1', '_seed2') if v != 'hb' else ('',): put(f'hb_t{t}_q{q}' if v == 'hb' else f'b_{v}_t{t}_q{q}{e}', .2 + (c if q != 'none' else 0))
    for k in range(3): put(f'a_reader_{k}', .2)
    for tag in ('c', 'hc'): json.dump(dict(ids=ids, read={'none': {'0': [[1.] + [1] * 6] * len(ids)}, 'm': {'5': [[1.] + [0] * 6] * len(ids)}}), open(tmp_path / f'{tag}_s0_0.json', 'w'))
    ch = dict(text={'5': 'm'}, silent={'5': 'none'}, both={}); best = lambda n, m: dict(name=n, method=m, weight={'0.9': '+0.00'})
    N = dict(a={'reader': dict(seeds=[0, 1, 2])}, b=dict(sight=7, best=dict(whole=best('whole, trained with the prior', 'prior'), short=best('short, plain', 'plain'))), c=dict(choice=ch), hmm=dict(choice=ch))
    V = T.all_values(N, str(tmp_path)); rise = lambda k: T.compare(V['b'][k]['rise'], n=300)['mean']
    assert rise('whole, plain, 0.9') == pytest.approx(.3, abs=.05) and rise('NAMED whole view: whole, trained with the prior, 0.9') == pytest.approx(.1, abs=.04) and rise('NAMED short view: short, plain, 0.9') == pytest.approx(0, abs=.04)
    assert all(int(i.split('_c')[1]) * 2 % 4 > 0 or i.split('_')[1] == 'l' for i in V['b']['whole, plain, 0.9']['rise'])      # only sentences that break the rule
    assert T.compare(V['c']['HMM']['NAMED text 5: m'], V['c']['HMM']['no recording'], n=100)['mean'] == -1 and V['c']['reader']['NAMED silent 5: none'] == V['c']['reader']['no recording']
    T.report(V); assert 'NAMED whole view' in capsys.readouterr().out
    from r7_opponents_run import G
    monkeypatch.setattr(G, 'items', lambda s: [dict(code=f'c{k:03d}') for k in range(40)]); W = T.numbered(V); assert set(W['a']['reader']['words']) == {i.replace('_c', '_') for i in ids}


def test_a_reader_is_found_although_the_list_sorts_its_settings():
    from r7_opponents_run import BASE, name
    c = dict(BASE, kind='conformer', goal='all'); named = json.loads(json.dumps(dict(a=dict(reader=dict(folder='x', config=c, seeds=[0, 1])), c=dict(config=c, folder='x', settings=[], both=[])), sort_keys=True))
    js = T.jobs(named, 'tune', '/nowhere'); assert {name(j['config']) for j in js if j['part'] == 'a'} == {name(dict(c, seed=s)) for s in (0, 1)}
    assert {name(j['config']) for j in js if j['part'] == 'c'} == {name(c)}
