"""The app window's server (hush/ui/server.py), without a camera or the models: what it answers, what it refuses,
and the small pieces it adds around the app (messages, vocabulary edits, fixes, typing while its window is in front)."""
import os, sys, json, http.client
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest

from hush import app as happ
from hush.ui import server


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setattr(server, 'SETTINGS_FILE', str(tmp_path / 'ui_settings.json'))
    monkeypatch.setattr(server, 'HISTORY_FILE', str(tmp_path / 'ui_history.json'))
    a = happ.parse_args(['--vocab', str(tmp_path / 'vocabulary.txt')])
    h = server.Hub(a)  # not loaded: no camera, no model
    httpd, url = server.serve(h, 0)
    h.port = httpd.server_address[1]
    yield h
    httpd.shutdown()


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
