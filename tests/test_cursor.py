"""Text before the cursor (hush/cursor.py), against a stand-in for the macOS Accessibility calls.
The real calls were never run: this machine is not a Mac."""
import types

import pytest

from hush import cursor
from hush.app import Hush, parse_args


class Range:
    def __init__(self, location, length):
        self.location, self.length = location, length


class FakeAX:
    """The few ApplicationServices functions hush.cursor uses, over one focused element given as a dict."""
    kAXValueCFRangeType = 4

    def __init__(self, focused=None, trusted=True, string_for_range=True, broken_get_value=False):
        self.focused, self.trusted = focused, trusted
        self.string_for_range, self.broken_get_value = string_for_range, broken_get_value
        self.asked = []          # every attribute that was read
        self.timeout = None

    def AXIsProcessTrusted(self):
        return self.trusted

    def AXUIElementCreateSystemWide(self):
        return 'system'

    def AXUIElementSetMessagingTimeout(self, el, seconds):
        self.timeout = seconds

    def AXUIElementCopyAttributeValue(self, el, name, _):
        self.asked.append(name)
        if el == 'system':
            return (0, self.focused) if name == 'AXFocusedUIElement' and self.focused is not None else (-25204, None)
        return (0, el[name]) if name in el else (-25205, None)

    def AXValueGetValue(self, value, kind, _):
        if self.broken_get_value:
            raise TypeError('no wrapper in this PyObjC')
        return True, value

    def AXValueCreate(self, kind, rng):
        return Range(*rng)

    def AXUIElementCopyParameterizedAttributeValue(self, el, name, param, _):
        self.asked.append(name)
        if not self.string_for_range:
            return -25205, None
        u = el['AXValue'].encode('utf-16-le')
        return 0, u[2 * param.location:2 * (param.location + param.length)].decode('utf-16-le')


class ReprRange(Range):
    def __str__(self):
        return f'<AXValue 0x1 {{value = location:{self.location} length:{self.length} type = kAXValueCFRangeType}}>'


def field(text, at=None, role='AXTextArea', subrole=None, sel=0, rng=Range):
    el = {'AXRole': role, 'AXValue': text, 'AXSelectedTextRange': rng(len(text) if at is None else at, sel)}
    if subrole:
        el['AXSubrole'] = subrole
    return el


def test_reads_the_text_before_the_insertion_point():
    ax = FakeAX(field('Dear Ana, the report is late. Sorry', at=29))
    assert cursor.text_before_cursor(ax=ax) == 'Dear Ana, the report is late.'
    assert ax.timeout == cursor.TIMEOUT_S
    assert 'AXValue' not in ax.asked   # only the stretch before the cursor was asked for, not the whole document


def test_at_most_max_chars_and_a_selection_counts_from_its_start():
    text = 'x' * 3000 + ' the end'
    assert cursor.text_before_cursor(100, ax=FakeAX(field(text))) == text[-100:]
    assert cursor.text_before_cursor(ax=FakeAX(field('one two three', at=4, sel=3))) == 'one '


def test_password_fields_are_never_read():
    for el in (field('hunter2', role='AXSecureTextField'), field('hunter2', role='AXTextField', subrole='AXSecureTextField')):
        ax = FakeAX(el)
        assert cursor.text_before_cursor(ax=ax) is None
        assert 'AXValue' not in ax.asked and 'AXStringForRange' not in ax.asked and 'AXSelectedTextRange' not in ax.asked


def test_only_text_fields_are_read():
    ax = FakeAX(field('Save', role='AXButton'))
    assert cursor.text_before_cursor(ax=ax) is None and 'AXValue' not in ax.asked


def test_no_permission_no_focus_no_value_no_range_give_none():
    assert cursor.text_before_cursor(ax=FakeAX(field('some text'), trusted=False)) is None
    assert cursor.text_before_cursor(ax=FakeAX(None)) is None
    assert cursor.text_before_cursor(ax=FakeAX({'AXRole': 'AXTextArea'})) is None
    no_value = {'AXRole': 'AXTextArea', 'AXSelectedTextRange': Range(3, 0)}
    assert cursor.text_before_cursor(ax=FakeAX(no_value, string_for_range=False)) is None


def test_not_macos_gives_none(monkeypatch):
    monkeypatch.setattr(cursor.sys, 'platform', 'linux')
    assert cursor._load() is None and cursor.text_before_cursor() is None and not cursor.available()


def test_empty_field_is_empty_not_unreadable():
    assert cursor.text_before_cursor(ax=FakeAX(field(''))) == ''


def test_falls_back_to_the_whole_value_and_counts_utf16_units():
    text = 'Caf\u00e9 \U0001F600 ok then'   # the emoji is two UTF-16 units
    at = len('Caf\u00e9 \U0001F600 ok'.encode('utf-16-le')) // 2
    ax = FakeAX(field(text, at=at), string_for_range=False)
    assert cursor.text_before_cursor(ax=ax) == 'Caf\u00e9 \U0001F600 ok'


def test_range_read_from_the_description_when_the_value_call_fails():
    ax = FakeAX(field('hello there you', at=11, rng=ReprRange), broken_get_value=True)
    assert cursor.text_before_cursor(ax=ax) == 'hello there'


def test_an_exception_never_escapes_and_never_carries_the_text():
    class Boom(FakeAX):
        def AXUIElementCopyAttributeValue(self, el, name, _):
            if name == 'AXSelectedTextRange':
                raise RuntimeError('secret document text')
            return super().AXUIElementCopyAttributeValue(el, name, _)
    assert cursor.text_before_cursor(ax=Boom(field('secret document text'))) is None


def test_context_uses_the_cursor_text_or_falls_back_to_history():
    hist = 'What Hush typed before.'
    assert cursor.context(hist, reader=lambda n: None) == hist
    assert cursor.context(hist, reader=lambda n: '') == ''   # an empty document: no context, not a stale one
    doc = 'The user fixed this sentence by hand in the editor.'
    assert cursor.context(hist, reader=lambda n: doc) == doc
    cut = 'ord ' + 'more words ' * 20
    assert cursor.context(hist, max_chars=len(cut), reader=lambda n: cut) == cut[4:]


def test_the_flag_implies_context_and_is_off_by_default():
    assert not parse_args([]).cursor_context
    a = parse_args(['--cursor-context'])
    assert a.cursor_context and a.context


def test_the_app_reads_the_cursor_only_with_the_flag_and_keeps_nothing(monkeypatch):
    calls = []
    def reader(n=cursor.MAX_CHARS):
        calls.append(n)
        return 'Text that is in the document, typed by hand before.'
    monkeypatch.setattr(cursor, 'text_before_cursor', reader)
    h = Hush.__new__(Hush)
    h.history = ['Hush typed this.']
    h.a = types.SimpleNamespace(cursor_context=False)
    assert h.rerank_context() == 'Hush typed this.' and calls == []
    h.a = types.SimpleNamespace(cursor_context=True)
    assert h.rerank_context() == 'Text that is in the document, typed by hand before.'
    assert h.history == ['Hush typed this.'] and h.context == 'Hush typed this.'   # the cursor text is kept nowhere
    assert all('document' not in str(v) for v in vars(h).values())


def test_context_history_stops_at_another_app_or_a_long_pause():
    from hush.app import Hush, CONTEXT_GAP_S
    h = Hush.__new__(Hush)
    h.history = ['In the mail app.', 'Notes one.', 'Notes two.', 'Notes three.']
    t = 1000.0
    h.history_where = [(11, t), (22, t + 10), (22, t + 20 + CONTEXT_GAP_S), (22, t + 30 + CONTEXT_GAP_S)]
    now = t + 40 + CONTEXT_GAP_S
    assert h._recent_history(now=now, app=22) == ['Notes two.', 'Notes three.']   # the long pause ends it
    assert h._recent_history(now=now, app=11) == []                               # typing into another app now
    h.history_where = [(11, t), (22, t + 10), (22, t + 20), (22, t + 30)]
    assert h._recent_history(now=t + 40, app=22) == ['Notes one.', 'Notes two.', 'Notes three.']
    assert h._recent_history(now=t + 40 + CONTEXT_GAP_S + 1, app=22) == []        # nothing for 10 minutes
    h.history_where = [(None, t), (None, t + 10), (None, t + 20), (None, t + 30)]  # app unknown (not macOS)
    assert h._recent_history(now=t + 40, app=None) == h.history
    h.history_where = []                                                           # set by hand, as older tests do
    assert h._recent_history(now=t, app=None) == h.history


def test_focused_app_reads_only_the_process_id():
    class AX:
        asked = []
        def AXIsProcessTrusted(self): return True
        def AXUIElementCreateSystemWide(self): return 'system'
        def AXUIElementSetMessagingTimeout(self, el, s): pass
        def AXUIElementCopyAttributeValue(self, el, name, _):
            self.asked.append(name)
            return (0, 'app') if name == 'AXFocusedApplication' else (-25205, None)
        def AXUIElementGetPid(self, el, _): return (0, 4242)
    from hush import cursor
    ax = AX()
    assert cursor.focused_app(ax=ax) == 4242 and ax.asked == ['AXFocusedApplication']
    class Untrusted(AX):
        def AXIsProcessTrusted(self): return False
    assert cursor.focused_app(ax=Untrusted()) is None
    class Broken(AX):
        def AXUIElementGetPid(self, el, _): raise RuntimeError('no')
    assert cursor.focused_app(ax=Broken()) is None
