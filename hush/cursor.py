"""The text before the cursor in the app you are typing into (`--cursor-context`, macOS only).

`--context` picks between the lip-reader's guesses with what was written just before. Hush's own record of that
(the sentences it typed this session) misses everything typed or fixed by hand, and everything that was already in
the document. With Hush's own errors left in the context most of the gain is gone, and text from another
document makes results worse (docs/research/cursor_context.md). So this asks the system for the real text: up to MAX_CHARS
characters before the insertion point of the focused text field, through the macOS Accessibility API, which Hush
already has permission for (it is how Hush types).

Rules, all enforced here:
  * password fields are never read (role or subrole AXSecureTextField), and nothing but a text field is read;
  * the text is returned to the caller and kept nowhere: not on disk, not in a log, not in an error message;
  * it is read only when asked (the app asks when a sentence has just been mouthed);
  * any failure returns None, and the caller falls back to Hush's own history: no permission, not macOS,
    PyObjC missing, no focused element, an element without text, an app that does not answer in time.

NOT TESTED ON A MAC: written and unit-tested on Linux against a stand-in for the Accessibility calls
(tests/test_cursor.py). The call signatures follow PyObjC's ApplicationServices bindings.
"""
import re
import sys

MAX_CHARS = 1000      # about 150-200 words; the re-ranker uses the last 100
TIMEOUT_S = 0.25      # an app that does not answer within this is skipped
TEXT_ROLES = ('AXTextArea', 'AXTextField', 'AXComboBox')
SECURE = 'AXSecureTextField'
_RANGE_TYPE = 4       # kAXValueCFRangeType
_NAMES = ('AXIsProcessTrusted', 'AXUIElementCreateSystemWide', 'AXUIElementSetMessagingTimeout',
          'AXUIElementCopyAttributeValue', 'AXUIElementCopyParameterizedAttributeValue', 'AXValueGetValue',
          'AXValueCreate', 'AXUIElementGetPid')


def _load():
    """PyObjC's Accessibility functions, or None where they do not exist."""
    if sys.platform != 'darwin':
        return None
    try:
        import ApplicationServices
        # PyObjC looks these names up lazily, and two threads doing that at once can race (the KeyError
        # 'AXIsProcessTrusted' seen with pynput, see hush/app.py). available() runs this at start, on the main thread.
        for name in _NAMES:
            getattr(ApplicationServices, name)
        return ApplicationServices
    except Exception:
        return None


def available(ax=None):
    """Can the text before the cursor be read here at all? (macOS, PyObjC, and the Accessibility permission.)"""
    ax = ax or _load()
    try:
        return bool(ax and ax.AXIsProcessTrusted())
    except Exception:
        return False


def _attr(ax, element, name):
    err, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    return value if err == 0 else None


def _range(ax, value):
    """(location, length) of an AXValue holding a CFRange, in UTF-16 units; None if it cannot be read."""
    try:
        ok, r = ax.AXValueGetValue(value, getattr(ax, 'kAXValueCFRangeType', _RANGE_TYPE), None)
        if ok:
            return (int(r.location), int(r.length)) if hasattr(r, 'location') else (int(r[0]), int(r[1]))
    except Exception:
        pass
    m = re.search(r'location:\s*(\d+)\s+length:\s*(\d+)', str(value))  # older PyObjC: only the description has it
    return (int(m.group(1)), int(m.group(2))) if m else None


def _slice_utf16(text, start, end):
    """text[start:end] where the positions count UTF-16 units, as the Accessibility API does."""
    return text.encode('utf-16-le', 'surrogatepass')[2 * start:2 * end].decode('utf-16-le', 'ignore')


def text_before_cursor(max_chars=MAX_CHARS, ax=None):
    """Up to max_chars characters before the insertion point of the focused text field ('' if the field is
    empty or the cursor is at its start), or None if nothing may or can be read. Never raises."""
    try:
        ax = ax or _load()
        if ax is None or not ax.AXIsProcessTrusted():
            return None
        system = ax.AXUIElementCreateSystemWide()
        try:
            ax.AXUIElementSetMessagingTimeout(system, TIMEOUT_S)
        except Exception:
            pass
        el = _attr(ax, system, 'AXFocusedUIElement')
        if el is None:
            return None
        role, subrole = _attr(ax, el, 'AXRole'), _attr(ax, el, 'AXSubrole')
        if SECURE in (role, subrole) or role not in TEXT_ROLES:
            return None
        sel = _attr(ax, el, 'AXSelectedTextRange')
        rng = _range(ax, sel) if sel is not None else None
        if rng is None:
            return None  # no insertion point: we would not know which part of the text comes before it
        end = rng[0]
        start = max(0, end - max_chars)
        if end == 0:
            return ''
        text = None
        try:  # ask for just this stretch: the rest of the document never enters this process
            want = ax.AXValueCreate(getattr(ax, 'kAXValueCFRangeType', _RANGE_TYPE), (start, end - start))
            err, got = ax.AXUIElementCopyParameterizedAttributeValue(el, 'AXStringForRange', want, None)
            if err == 0 and isinstance(got, str):
                text = got
        except Exception:
            text = None
        if text is None:  # fields that only give their whole value
            value = _attr(ax, el, 'AXValue')
            if not isinstance(value, str):
                return None
            text = _slice_utf16(value, start, end)
        return str(text)[-max_chars:]
    except Exception:
        return None  # never the text, and never the exception's message: it could quote the text


def focused_app(ax=None):
    """The process id of the app with the keyboard focus, or None (not macOS, no permission, no answer). Never raises.
    Only the id is read: no window title, no text."""
    try:
        ax = ax or _load()
        if ax is None or not ax.AXIsProcessTrusted():
            return None
        system = ax.AXUIElementCreateSystemWide()
        try:
            ax.AXUIElementSetMessagingTimeout(system, TIMEOUT_S)
        except Exception:
            pass
        app = _attr(ax, system, 'AXFocusedApplication')
        if app is None:
            return None
        err, pid = ax.AXUIElementGetPid(app, None)
        return int(pid) if err == 0 else None
    except Exception:
        return None


def context(history_text, max_chars=MAX_CHARS, reader=None):
    """The context for re-ranking: the text before the cursor if the focused field could be read, else Hush's own
    history. An empty field counts as read: a new, empty document gets no context, not the sentences Hush typed
    into another one (text from another document cost 2.4 points where the right text gained 2.6)."""
    text = (reader or text_before_cursor)(max_chars)
    if text is None:
        return history_text
    if len(text) >= max_chars and ' ' in text:
        text = text.split(' ', 1)[1]  # the cut fell inside a word: drop the piece
    return text
