"""The app window's server (hush/ui/server.py), without a camera or the models: what it answers, what it refuses,
and the small pieces it adds around the app (messages, vocabulary edits, fixes, typing while its window is in front)."""
import os, sys, json, time, http.client
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest

from hush import app as happ
from hush.ui import server


@pytest.fixture
def hub(tmp_path, monkeypatch):
    from eval.e2e_harness import isolate_home
    restore = isolate_home(str(tmp_path))   # nothing here opens the real ~/.hush (an audit hook checks)
    monkeypatch.setattr(server, 'SETTINGS_FILE', str(tmp_path / 'ui_settings.json'))
    monkeypatch.setattr(server, 'HISTORY_FILE', str(tmp_path / 'ui_history.json'))
    a = happ.parse_args(['--vocab', str(tmp_path / 'vocabulary.txt')])
    h = server.Hub(a)  # not loaded: no camera, no model
    httpd, url = server.serve(h, 0)
    h.port = httpd.server_address[1]
    yield h
    httpd.shutdown()
    restore()
    from eval.e2e_harness import privacy_violations
    assert privacy_violations() == [], 'the real ~/.hush was touched'


def request(hub, method, path, body=None, headers=None):
    c = http.client.HTTPConnection('127.0.0.1', hub.port, timeout=5)
    hdrs = {'Content-Type': 'application/json'} if body is not None else {}
    hdrs.update(headers or {})
    c.request(method, path, body=None if body is None else json.dumps(body), headers=hdrs)
    r = c.getresponse(); data = r.read()
    try:
        data = json.loads(data)
    except Exception:
        pass
    return r.status, data


def test_messages_read_in_the_windows_voice():
    assert server.ui_message('Too short - mouth a whole sentence') == 'Too short. Mouth a whole sentence.'
    assert server.ui_message('Learned: kubernetes, auth') == 'Added to your dictionary: kubernetes, auth.'
    assert server.ui_message('Saved as training data - run hush.adapt later to learn from it') is None
    assert server.ui_message('30 clips - press t to train on them now (or keep going)') == '30 clips. Train now, or keep going.'
    assert server.ui_message('something new') == 'something new'


def test_always_types_like_a_dictation_app(hub):
    assert hub.a.min_confidence < -50  # unsure sentences are typed and marked, not held back


def test_state_while_loading(hub):
    code, st = request(hub, 'GET', '/api/state')
    assert code == 200 and st['phase'] == 'loading' and st['status'] == 'loading'
    assert st['history'] == [] and st['vocab'] == [] and st['settings']['learn'] is True


def test_refuses_other_sites(hub):
    assert request(hub, 'GET', '/api/state', headers={'Host': f'evil.example:{hub.port}'})[0] == 403
    assert request(hub, 'POST', '/api/toggle', {}, headers={'Origin': 'http://evil.example'})[0] == 403
    assert request(hub, 'POST', '/api/toggle', None, headers={'Content-Type': 'text/plain', 'Content-Length': '0'})[0] == 403
    assert request(hub, 'GET', '/../server.py')[0] == 404
    assert request(hub, 'GET', '/assets/../../server.py')[0] == 404


def test_actions_wait_for_the_model(hub):
    code, st = request(hub, 'POST', '/api/toggle', {})
    assert code == 409 and 'getting ready' in st['error']


def test_settings_are_saved(hub):
    code, st = request(hub, 'POST', '/api/settings', {'handsfree': True, 'copy': True, 'learn': False})
    assert code == 200 and st['settings'] == dict(st['settings'], handsfree=True, copy=True, learn=False)
    assert json.load(open(server.SETTINGS_FILE)) == {'handsfree': True, 'copy': True, 'learn': False}


def test_fix_from_history(hub):
    hub.on_result(dict(text='Push to prod.', alts=['Push to brod.', 'Bush to prod.'], conf=-9.0, crops=None), copied=False)
    sid = hub.history[-1]['id']
    assert hub.history[-1]['unsure'] is True  # far below the confidence threshold
    assert hub.use_text(sid, 'Push to prod now') is None
    h = hub.history[-1]
    assert h['text'] == 'Push to prod now.' and h['alts'][0] == 'Push to prod.' and h['fixed']
    assert json.load(open(server.HISTORY_FILE))[-1]['text'] == 'Push to prod now.'
    assert hub.use_text('nope', 'x y') is not None


def test_vocabulary_add_and_remove(hub, tmp_path):
    path = hub.vocab_path()
    with open(path, 'w') as f:
        f.write('# header\nkubernetes  # from a correction\nauth  # added by you\n')
    words = server.read_vocabulary(path)
    assert words == [dict(word='kubernetes', learned=True), dict(word='auth', learned=False)]
    assert server.remove_word(path, 'AUTH') and not server.remove_word(path, 'auth')
    assert [w['word'] for w in server.read_vocabulary(path)] == ['kubernetes']
    assert open(path).read().startswith('# header')


def test_copies_instead_of_typing_into_its_own_window(hub, monkeypatch):
    typed = []

    class FakeKeyboard:
        def type(self, text): typed.append(text)
        def press(self, k): typed.append('<bs>')
        def release(self, k): pass

    t = server.FocusAwareTypist(False, hub)
    t.kb, t.Key = FakeKeyboard(), type('K', (), {'backspace': 'bs'})
    monkeypatch.setitem(sys.modules, 'pyperclip', type('P', (), {'copy': staticmethod(lambda s: typed.append('copied:' + s))}))
    hub.window_focused = False
    t.type('Hello there. ')
    assert typed == ['Hello there. '] and not t.copied
    typed.clear(); hub.window_focused = True
    t.type('Ship it. ')
    assert typed == ['copied:Ship it. '] and t.copied and t.copy_only is False
    typed.clear(); t.replace_last('Fixed. ')
    assert typed == ['copied:Fixed. ']  # no backspaces into the window


# ------------------------------------------------------------------------------------------------ word fixes
WORDS = [('we changed the economics for the bad guys', -5.0), ('we change the economics for the bad guys', -6.0),
         ('we changed the economics of the bad guys', -7.0), ('we changed the economics for the bad guy', -8.0)]


class Keys:
    """What reaches the app you are writing in."""
    def __init__(self): self.text = ''; self.log = []
    def type(self, text): self.text += text; self.log.append(text)
    def press(self, k): self.text = self.text[:-1]; self.log.append('<')
    def release(self, k): pass


@pytest.fixture
def typed(hub, tmp_path, monkeypatch):
    """The hub with the app's correction code behind it (no camera, no model) and one typed sentence with word
    slots. Everything the app would keep in ~/.hush goes to a temporary folder."""
    import threading
    clips = {}
    monkeypatch.setitem(sys.modules, 'pyperclip', type('P', (), {'copy': staticmethod(lambda s: clips.update(text=s))}))
    app = server.HushUI.__new__(server.HushUI)
    app.hub, app.a = hub, hub.a
    app.lock = threading.Lock(); app.pending = app.last = None; app.history = []; app.key_down = app.recording = False
    app.jobs = type('J', (), dict(unfinished_tasks=0))(); app.plm = None
    app.vocab_file = hub.a.vocab; app.vocab_dirty = False; app.warn = ''; app.warn_until = 0
    app.rec = type('R', (), dict(adapter_loaded=False, voting=False))()
    app.typist = server.FocusAwareTypist(False, hub)
    app.typist.kb, app.typist.Key = Keys(), type('K', (), {'backspace': 'bs'})
    hub.app, hub.phase = app, 'ready'
    result = dict(text='We changed the economics for the bad guys.', alts=['We change the economics for the bad guys.'],
                  conf=-0.2, crops=np.zeros((3, 4, 4), np.uint8), cands=[(t.split(), s) for t, s in WORDS])
    result['words'] = app._word_edit(result, result['text'])
    app._type_result(result)
    hub.screen, hub.clips, hub.home = app.typist.kb, clips, os.path.join(str(tmp_path), '.hush')
    yield hub


def pairs(hub):
    d = os.path.join(hub.home, 'calib')
    return sorted(open(os.path.join(d, f)).read() for f in os.listdir(d) if f.endswith('.txt')) if os.path.isdir(d) else []


def test_the_last_sentence_comes_word_by_word(typed):
    code, st = request(typed, 'GET', '/api/state')
    s = st['history'][0]
    assert ''.join(w['text'] + ' ' for w in s['words']).strip() == s['text'] == 'We changed the economics for the bad guys.'
    by = {w['text']: w for w in s['words']}
    assert by['changed']['flag'] and by['changed']['alts'] == ['change']       # in doubt, with its other guess
    assert by['for']['flag'] and by['guys.']['alts'] == ['guy']
    assert not by['We']['flag'] and by['We']['alts'] == []
    # an older sentence has no word slots: only the last one can still be retyped
    typed.app._type_result(dict(text='Next one.', alts=[], conf=-0.2, crops=None, words=None))
    code, st = request(typed, 'GET', '/api/state')
    assert all('words' not in s for s in st['history'])


def test_a_word_fix_retypes_from_that_word_and_saves_one_pair(typed):
    sid = typed.history[-1]['id']; slot = {w['text']: w['slot'] for w in typed.state()['history'][0]['words']}
    n = len(typed.screen.log)
    code, st = request(typed, 'POST', '/api/history/word', dict(id=sid, slot=slot['changed'], text='change'))
    assert code == 200 and st['history'][0]['text'] == 'We change the economics for the bad guys.'
    assert st['history'][0]['fixed']
    assert typed.screen.text == 'We change the economics for the bad guys. '
    log = typed.screen.log[n:]
    assert log.count('<') == len('d the economics for the bad guys. ') and log[-1] == ' the economics for the bad guys. '
    assert pairs(typed) == ['We change the economics for the bad guys']
    assert json.load(open(server.HISTORY_FILE))[-1]['text'] == 'We change the economics for the bad guys.'
    # a second fix, typed this time: still one pair for the clip, and the typed word is learned
    code, st = request(typed, 'POST', '/api/history/word', dict(id=sid, slot=slot['guys.'], text='Kubernetes'))
    assert code == 200 and typed.screen.text == 'We change the economics for the bad Kubernetes. '
    assert pairs(typed) == ['We change the economics for the bad Kubernetes']
    assert 'kubernetes' in open(typed.a.vocab).read().lower()
    words = {w['slot']: w for w in st['history'][0]['words']}
    assert words[slot['changed']]['alts'] == ['changed']             # the first guess can be had back
    assert words[slot['guys.']]['alts'] == ['guys', 'guy']


def test_a_word_fix_from_hushs_own_window_is_copied_not_typed(typed):
    """Hush cannot tell which app comes to the front next, so it never owes backspaces: it copies."""
    sid = typed.history[-1]['id']; slot = {w['text']: w['slot'] for w in typed.state()['history'][0]['words']}
    request(typed, 'POST', '/api/focus', dict(focused=True))
    before, n = typed.screen.text, len(typed.screen.log)
    code, st = request(typed, 'POST', '/api/history/word', dict(id=sid, slot=slot['for'], text='of'))
    assert typed.clips == {'text': 'We changed the economics of the bad guys. '}
    assert typed.message['text'] == 'Copied. Paste it over the old sentence.'
    code, st = request(typed, 'POST', '/api/history/word', dict(id=sid, slot=slot['guys.'], text='guy'))
    assert st['history'][0]['text'] == 'We changed the economics of the bad guy.' and 'retypes' not in st['history'][0]
    assert typed.clips == {'text': 'We changed the economics of the bad guy. '}
    assert pairs(typed) == ['We changed the economics of the bad guy']   # saved at once, one pair for the clip
    request(typed, 'POST', '/api/focus', dict(focused=False))
    time.sleep(0.5)
    assert typed.screen.text == before and typed.screen.log[n:] == []    # no key, then or when the window is left


def test_a_word_fix_of_a_copied_sentence_is_copied(typed):
    typed.window_focused = True
    typed.app._type_result(dict(text='We changed the economics for the bad guys.', alts=[], conf=-0.2, crops=None,
                                cands=[(t.split(), s) for t, s in WORDS]))   # copied: Hush's window was in front
    r = typed.app.last; r['words'] = typed.app._word_edit(r, r['text'])
    n = len(typed.screen.log)
    code, st = request(typed, 'POST', '/api/history/word', dict(id=r['ui_id'], slot=1, text='change'))
    assert code == 200 and typed.clips == {'text': 'We change the economics for the bad guys. '}
    assert typed.screen.log[n:] == []
    assert typed.message['text'] == 'Copied. Paste it over the old sentence.'


def test_the_rest_is_read_again_after_a_fix_in_the_window(typed):
    """The window offers the new sentences and guesses. What stands there changes only when you pick one."""
    import queue
    app = typed.app; app.jobs = queue.Queue(); app.typing = None; r = app.last; r['enc'] = 'enc'
    app.rec.read_on = lambda enc, words, rest, nbest: ([(dict(text=' '.join(words + 'THE ECONOMICS OF THE BAD GUY'.split()), score=-1.0))], -3.0)
    sid = r['ui_id']; slot = {w['text']: w['slot'] for w in typed.state()['history'][0]['words']}
    fix = lambda slot, text, was: request(typed, 'POST', '/api/history/word', dict(id=sid, slot=slot, text=text, was=was))[0]
    typed.window_focused = True; before = list(typed.screen.log)
    assert fix(slot['changed'], 'change', 'changed') == 200 and not typed.state()['history'][0]['again']
    request(typed, 'POST', '/api/history/choosing', dict(on=True)); assert not app._read_rest(r)          # a menu is open: it stays as it is
    request(typed, 'POST', '/api/history/choosing', dict(on=False)); clip = typed.clips['text']; assert app._read_rest(r)
    h = typed.state()['history'][0]
    assert h['text'] == 'We change the economics for the bad guys.' and typed.clips['text'] == clip and typed.screen.log == before     # nothing moved
    assert h['again'] and h['alts'] == ['We change the economics of the bad guy.']
    at = {w['text']: w['slot'] for w in h['words']}
    assert next(w for w in h['words'] if w['text'] == 'for')['alts'] == ['of']
    assert fix(at['for'], 'of', 'from') == 409                        # not the word you saw: refused, not put in the wrong place
    request(typed, 'POST', '/api/history/choosing', dict(on=True, at=2)); request(typed, 'POST', '/api/history/choosing', dict(on=False, at=1))
    assert not app._read_rest(r)                                      # "closed" was sent first and came last: still open
    assert fix(at['for'], 'of', 'for') == 200 and app._read_rest(r)
    at = {w['text']: w['slot'] for w in typed.state()['history'][0]['words']}
    assert fix(at['guys.'], 'guy', 'guys.') == 200 and fix(at['guys.'], 'guys', 'guy.') == 200
    assert fix(at['We'], 'They', 'We') == 200 and not app._read_rest(r)    # you chose a later word, though it is the first guess again


def test_a_repeated_sentence_stays_one_line_in_the_history(typed, monkeypatch):
    """--repeats (hush.app.Hush._settle_repeat): the surer reading, with the other one offered under it."""
    from hush import cursor
    monkeypatch.setattr(cursor, 'text_before_cursor', lambda *a: typed.screen.text)
    old = typed.app.last; new = dict(text='We chained the economics.', alts=[], conf=-0.1, crops=None, words=None, at=1.0)
    typed.app._settle_repeat(old, new)
    h = typed.state()['history']
    assert len(h) == 1 and h[0]['text'] == new['text'] and h[0]['alts'][0] == old['text'] and typed.screen.text == new['text'] + ' '
    assert typed.results[h[0]['id']] is new                                   # a fix from the page now teaches with this clip
    # Hush's own window in front: what was typed cannot be reached, so it stays and the new reading is offered
    monkeypatch.setattr(cursor, 'text_before_cursor', lambda *a: '')
    third = dict(new, text='We change the economics.', alts=[], conf=-0.05)
    typed.app._settle_repeat(new, third)
    h = typed.state()['history']
    assert len(h) == 1 and h[0]['text'] == new['text'] and h[0]['alts'][0] == third['text'] and typed.screen.text == new['text'] + ' '


def test_word_fixes_are_refused_cleanly(typed):
    sid = typed.history[-1]['id']
    assert request(typed, 'POST', '/api/history/word', dict(id='nope', slot=1, text='x'))[0] == 409
    assert request(typed, 'POST', '/api/history/word', dict(id=sid, slot=99, text='x'))[0] == 409
    assert request(typed, 'POST', '/api/history/word', dict(id=sid, slot='one', text='x'))[0] == 409
    code, st = request(typed, 'POST', '/api/history/word', dict(id=sid, slot=1, text='changed'))   # no change
    assert code == 409 and 'Couldn’t change that word' in st['error']
    assert typed.screen.text == 'We changed the economics for the bad guys. ' and pairs(typed) == []


def test_no_learn_saves_no_word_fix(typed):
    request(typed, 'POST', '/api/settings', {'learn': False})
    sid = typed.history[-1]['id']
    code, st = request(typed, 'POST', '/api/history/word', dict(id=sid, slot=1, text='Kubernetes'))
    assert code == 200 and typed.screen.text == 'We Kubernetes the economics for the bad guys. '
    assert pairs(typed) == [] and not os.path.exists(typed.a.vocab)


def test_a_sentence_fix_after_a_word_fix_keeps_one_pair(typed):
    sid = typed.history[-1]['id']
    typed.window_focused = True
    request(typed, 'POST', '/api/history/word', dict(id=sid, slot=1, text='change'))
    assert typed.use_text(sid, 'We charge the economics for the bad guys') is None
    assert pairs(typed) == ['We charge the economics for the bad guys']   # the word fix's pair was replaced
    assert 'words' not in typed.state()['history'][0]


def test_a_dropped_connection_prints_nothing_but_other_errors_do(capsys):
    from hush.ui.server import Server
    s = Server.__new__(Server)
    for e, shown in ((ConnectionResetError(54, 'reset'), False), (BrokenPipeError(), False), (KeyError('x'), True)):
        try: raise e
        except Exception: s.handle_error(None, ('127.0.0.1', 1))
        assert bool(capsys.readouterr().err) == shown
