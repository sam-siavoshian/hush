"""The Round 6 cohort tool (eval/cohort.py): splits, scoring, caption matching. No data or network needed."""
import json, os
import numpy as np
import pytest
from eval import cohort as C
from eval.r6_cohort_find import best_match, captions, sentences


def fake(n_rec=5, per=60, words=400):
    rng = np.random.default_rng(0)
    return [dict(name=f'S01_{r}_{i:03d}', rec=f'r{r}', text=f'SENTENCE NUMBER W{rng.integers(words)} HERE') for r in range(n_rec) for i in range(per)]


def test_splits_share_no_recording_and_no_sentence_and_do_not_depend_on_order():
    cl = fake(); s = C.make_splits(cl); by = {c['name']: c for c in cl}
    get = lambda k: [by[n] for n, v in s.items() if v == k]
    assert [len(get(k)) for k in C.SPLITS] == [50, 20, 150] or len(get('train')) >= 60
    learn = get('rec20') + get('train')
    assert not {c['rec'] for c in get('test')} & {c['rec'] for c in learn}
    assert not {c['text'] for c in get('test')} & {c['text'] for c in learn}
    assert C.make_splits(cl[::-1]) == s


def test_splits_refuse_too_little_material():
    assert C.make_splits(fake(n_rec=1)) is None and C.make_splits(fake(per=10)) is None


def test_norm():
    assert C.norm("It\u2019s 3 o'clock, right?") == "IT'S THREE O'CLOCK RIGHT"


def test_compare_is_paired_and_weighs_speakers_equally():
    refs = {f'S0{s}_{i}': 'A B C D' for s in (1, 2) for i in range(30 if s == 1 else 5)}
    bad = {n: 'A B C X' for n in refs}; good = dict(refs)
    r = C.compare(bad, good, refs, draws=200)
    assert r['a'] == pytest.approx(.25) and r['b'] == 0 and r['change'] == pytest.approx(-.25) and r['better'] == 2
    assert r['ci'] == pytest.approx((-.25, -.25)) and r['ci_speakers'] == pytest.approx((-.25, -.25))
    half = dict(bad, **{n: refs[n] for n in refs if n.startswith('S02')})
    assert C.compare(bad, half, refs, draws=200)['change'] == pytest.approx(-.125)
    lo, hi = C.compare(bad, half, refs, draws=400)['ci_speakers']
    assert lo == pytest.approx(-.25) and hi == pytest.approx(0)
    with pytest.raises(ValueError):
        C.compare(bad, {k: v for k, v in list(good.items())[1:]}, refs)


def test_captions_and_matching():
    srt = "1\r\n00:00:01,000 --> 00:00:03,000\r\n>> WE ARE FLOATING\r\n\r\n2\r\n00:00:03,000 --> 00:00:04,000\r\nIN SPACE.\r\n"
    cap = captions(srt); assert [w for _, w in cap] == 'WE ARE FLOATING IN SPACE'.split() and cap[0][0] == 1 and cap[-1][0] == 3.5
    assert best_match('ARE FLOATING IN'.split(), [w for _, w in cap]) == (0, 'ARE FLOATING IN'.split())
    assert best_match('ARE FLYING IN'.split(), [w for _, w in cap])[0] == 1


def test_sentences_are_cut_at_sentence_ends_only():
    w = [(0, .3, ' We'), (.3, .6, ' met'), (.6, .9, ' Dr.'), (.9, 1.5, ' Smith.'), (1.6, 2, ' Good'), (2, 2.5, ' day!'), (3, 3.2, ' And')]
    s = sentences(w); assert [x[2] for x in s] == ['We met Dr. Smith.', 'Good day!'] and s[0][0] == 0 and s[0][1] == 1.6 and s[1][0] == 1.5


@pytest.mark.skipif(not os.path.exists(C.LIST), reason='no list')
def test_the_committed_list_keeps_its_promises():
    if 'unknown' in C.fingerprint(): pytest.skip('the texts are not on this machine')
    assert C.fingerprint() == '3465f0f48d70'
    d = C.cohort(); g = {k: C.speakers(k) for k in ('tune', 'test', 'background')}
    assert len(g['tune']) == 4 and (not d['complete'] or len(g['test']) == 5)
    assert all({d['speakers'][s]['sex'] for s in g[k]} == {'F', 'M'} for k in ('tune',) + (('test',) if d['complete'] else ()))
    names = [c['name'] for s in C.speakers() for c in C.clips(s)]; assert len(names) == len(set(names))
    for s in C.speakers():
        te, rc, tr = (C.clips(s, k) for k in C.SPLITS); learn = rc + tr
        assert 34 <= len(te) <= 50 and 17 <= len(rc) <= 20 and 60 <= len(tr) <= 150
        assert not {c['rec'] for c in te} & {c['rec'] for c in learn} and not {c['text'] for c in te} & {c['text'] for c in learn}
        assert not {d['recordings'][c['rec']]['date'] for c in te} & {d['recordings'][c['rec']]['date'] for c in learn}
        assert all(1.5 <= c['end'] - c['start'] <= 10.01 and c['text'] == C.norm(c['text']) for c in te + learn)


def test_face_tile_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(C, 'DATA', str(tmp_path)); os.makedirs(tmp_path / 'faces' / 'S01')
    fr = [np.full((720, 1280, 3), 90, np.uint8) for _ in range(12)]; lm = np.random.default_rng(0).uniform([600, 300], [700, 400], (68, 2))
    C.save_face(C.face_path('S01_R001_0000000'), fr, [i / 30 for i in range(12)], [lm] * 5 + [None] + [lm] * 6)
    x, t, l = C.face('S01_R001_0000000')
    assert x.shape == (12, 224, 224, 3) and abs(int(x.mean()) - 90) < 2 and t[3] == pytest.approx(.1) and np.isnan(l[5]).all()
    assert 0 < l[0].min() and l[0].max() < 224


def test_long_sentences_are_cut_at_commas_and_lips_and_sound_find_their_offset():
    w = [(i * .8, i * .8 + .5, f' w{i}' + (',' if i == 7 else '.' if i == 15 else '')) for i in range(16)]
    assert [len(s[2].split()) for s in sentences(w)] == [8, 8]
    from eval.r6_cohort_find import lips_and_sound
    rng = np.random.default_rng(0); env = np.convolve(rng.random(200), np.ones(4) / 4, 'same'); x = (np.repeat(env, 640) * rng.normal(size=128000)).astype(np.float32)
    c = lips_and_sound(env[50:130][np.arange(80)], x, 53 / 25)   # the lips show what was heard 3 frames earlier
    assert max(c, key=c.get) == 3 and c[3] > .5


def test_no_names_and_no_addresses_in_the_list():
    assert C.short_id('iss071m261631527_NASA_Astronaut_Some_Body_Talks') == 'iss071m261631527' and C.short_id('Holiday video') is None
    if os.path.exists(C.LIST):
        r = C.cohort()['recordings']; assert all(set(v) == {'id', 'date', 'sha'} and v['id'].isalnum() for v in r.values())
        assert len({v['id'] for v in r.values()}) == len(r)


def test_webcam_pieces_are_cut_at_pauses_and_gaps_are_bridged():
    from eval import r6_cohort_webcam_make as M
    assert M.bridge([(0, 10), (15, 20), (40, 50)]) == [(0, 20), (40, 50)]
    rng = np.random.default_rng(0); x = rng.normal(size=16000 * 9) * .1; on = np.zeros(len(x), bool)
    for a, b in ((.5, 3), (3.6, 6), (6.6, 8.5)): on[int(a * 16000):int(b * 16000)] = True
    q = M.pauses((x * on + 1e-4 * rng.normal(size=len(x))).astype(np.float32)); assert len(q) == 4 and q[1][0] == pytest.approx(3, abs=.05)
    w = [[f'w{i}', t, t + .2] for i, t in enumerate([.6, 1.1, 1.7, 2.3, 3.7, 4.2, 4.8, 5.4])]
    s = M.sentences(w, q, 9); assert [len(z[2]) for z in s][:1] in ([4], [8]) and s[0][0] == pytest.approx(.2, abs=.06)


def test_webcam_split_is_by_time_and_prefers_sure_references():
    from eval import r6_cohort_webcam_make as M
    cl = [dict(name=f't@{i}', start=i * 10., end=i * 10. + 5, text=f'SENTENCE {i % 110}', same=i % 3 > 0) for i in range(120)]
    s = M.split(cl); by = {c['name']: c for c in cl}; g = lambda k: [by[n] for n, v in s.items() if v == k]
    assert min(c['start'] for c in g('test')) - max(c['end'] for c in g('train') + g('rec20')) >= 30
    assert len(g('rec20')) == 20 and len(g('test')) >= 30 and not {c['text'] for c in g('test')} & {c['text'] for c in g('train') + g('rec20')}
    many = [dict(c, text=c['name']) for c in cl] + [dict(name=f'u@{i}', start=1200 + i * 10., end=1205 + i * 10., text=f'U{i}', same=i % 2 == 0) for i in range(180)]
    t = M.split(many); b = {c['name']: c for c in many}; assert all(b[n]['same'] for n, v in t.items() if v == 'test')
    assert M.split(cl[:60]) is None and sum(v in ('rec20', 'train') for v in M.split(cl[:80]).values()) >= 40


def test_jump_finds_a_tracker_that_leaves_the_face():
    from eval.r6_cohort_repair import jump
    lm = np.zeros((40, 68, 2)); lm[:, 48:68, 0] = np.linspace(0, 20, 20); lm += np.linspace(0, 30, 40)[:, None, None]   # a face moving slowly
    assert jump(lm) < 0.2
    bad = lm.copy(); bad[17:22] += 90; bad[30] = np.nan
    assert jump(bad) > 3 and jump(lm[:1]) == 0


def test_webcam_list_keeps_its_rules():
    if not C.speakers('webcam') or 'unknown' in C.fingerprint(C.speakers('webcam')): pytest.skip('no webcam list, or no texts on this machine')
    d = C.cohort(C.WEBCAM); assert [s for s in C.speakers('webcam-tune')] == ['W01', 'W02', 'W03', 'W04']
    assert C.fingerprint(C.speakers('webcam-tune')) == 'a1bca289bb42'   # results refer to it: these people do not change any more
    assert d['complete'] and C.fingerprint(C.speakers('webcam-test')) == '395c20dbed2b'
    for s, v in d['speakers'].items():
        by = {k: [c for c in v['clips'] if c['split'] == k] for k in ('test', 'rec20', 'train')}; early = by['rec20'] + by['train']
        assert len(by['test']) >= 30 and len(by['rec20']) == 20 and len(by['train']) >= 20
        assert min(c['start'] for c in by['test']) - max(c['end'] for c in early) >= 29 and not {c['text'] for c in by['test']} & {c['text'] for c in early}
    assert not {'person', 'name'} & {k for r in d['recordings'].values() for k in r}


def test_saving_a_list_keeps_texts_private(tmp_path, monkeypatch):
    monkeypatch.setattr(C, 'TEXTS', str(tmp_path / 'private' / 'texts.json')); p = str(tmp_path / 'list.json')
    d = dict(speakers={'S99': dict(group='tune', clips=[dict(name='a', text='ONE TWO'), dict(name='b', text='THREE')])}, recordings={}, complete=True)
    C.save(p, d, public={'b'}); raw = open(p).read()
    assert 'ONE TWO' not in raw and 'THREE' in raw and [c['text'] for c in C.cohort(p)['speakers']['S99']['clips']] == ['ONE TWO', 'THREE']
    os.remove(C.TEXTS); assert 'text' not in C.cohort(p)['speakers']['S99']['clips'][0]


def test_no_spoken_text_in_the_public_files():
    for p in (C.LIST, C.WEBCAM):
        if os.path.exists(p): assert not any('text' in c for v in json.load(open(p))['speakers'].values() for c in v['clips'])
    p = os.path.join(os.path.dirname(C.LIST), 'r6_cohort_counts.json')
    if os.path.exists(p): assert all(isinstance(x, int) for w in json.load(open(p)).values() for s in w.values() for a in s.values() for v in a.values() for x in v)
