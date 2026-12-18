"""The macOS keyboard layout must be read on the main thread only (macOS stops the app otherwise)."""
import contextlib, sys, threading, types

from hush import app


def test_layout_read_once_on_main_thread_then_cached(monkeypatch):
    calls = []

    @contextlib.contextmanager
    def real_context():  # stands in for pynput's: records which thread asked
        calls.append(threading.current_thread() is threading.main_thread())
        yield (40, b'layout')

    looked_up = []
    class LazyHIServices:  # stands in for PyObjC's lazy module
        def __getattr__(self, name):
            looked_up.append((name, threading.current_thread() is threading.main_thread()))
            return lambda: True
    util = types.ModuleType('pynput._util.darwin'); util.keycode_context = real_context
    util.HIServices = LazyHIServices()
    kb = types.ModuleType('pynput.keyboard._darwin'); kb.keycode_context = real_context
    pkg_util = types.ModuleType('pynput._util'); pkg_util.darwin = util
    pkg_kb = types.ModuleType('pynput.keyboard'); pkg_kb._darwin = kb
    pkg = types.ModuleType('pynput'); pkg._util = pkg_util; pkg.keyboard = pkg_kb
    for name, mod in {'pynput': pkg, 'pynput._util': pkg_util, 'pynput._util.darwin': util,
                      'pynput.keyboard': pkg_kb, 'pynput.keyboard._darwin': kb}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sys, 'platform', 'darwin')

    app.prepare_keyboard()
    assert calls == [True]
    assert looked_up == [('AXIsProcessTrusted', True)]

    seen = []
    def from_loader_thread():  # what Controller() and Listener._run do on the loader / listener threads
        for mod in (util, kb):
            with mod.keycode_context() as ctx:
                seen.append(ctx)
    t = threading.Thread(target=from_loader_thread); t.start(); t.join()
    assert calls == [True], 'the real layout call ran off the main thread'
    assert seen == [(40, b'layout')] * 2


def test_other_platforms_untouched(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'linux')
    app.prepare_keyboard()  # nothing to do, nothing raised
