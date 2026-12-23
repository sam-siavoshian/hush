"""Shared code for the cursor-context experiment (docs/research/cursor_context.md): what `--context` gains when the
context is Hush's own earlier output instead of the true text. No model is loaded here.

LRS3 has video only for the test clips, not for the sentences spoken before them (earlier test clips of the same
talk cover 3% of the 100 context words). So Hush's output for the preceding sentences cannot be decoded. It is
simulated from real Hush results: the true preceding text is cut into utterances, and each utterance gets the errors
of one real Hush decode of another clip of the same length (a "donor" from the other splits): wrong, missing and
added words at the donor's positions, with the words Hush actually wrote, and the donor's flags (hush/wordnet.py)
and confidence. The text is then written as Hush writes it: sentence case, a full stop per utterance, no commas.
"""
import os, sys, re, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush import wordnet, quality
from hush.llm import to_sentence_case
from eval.wc_lib import load, edits
from eval.context_lib import clean_ctx, corrupt

OUT = '/home/user/data/cursorctx'
META = '/home/user/data/ctx/meta.json'
SPLIT_OF = lambda i: 'A' if i < 200 else ('B' if 300 <= i < 500 else 'C')
MAX_UTT = 12   # words; longer sentences of the transcript are cut at a comma, else in the middle


def norm_words(text):
    """Transcript text -> the words Hush would write (upper case, apostrophes kept, no other punctuation)."""
    text = text.replace('’', "'").replace('‘', "'")
    return [w.strip("'").upper() for w in re.findall(r"[A-Za-z0-9']+", text) if w.strip("'")]


def utterances(text):
    """Cut transcript text into utterances of at most MAX_UTT words: sentences, long ones cut at a comma (the one
    nearest the middle), else in the middle. Returns lists of words."""
    def cut(part):
        ws = norm_words(part)
        if len(ws) <= MAX_UTT: return [ws] if ws else []
        commas = [m.end() for m in re.finditer(r'[,;:\u2014]\s|\s-+\s', part)]
        commas = [c for c in commas if norm_words(part[:c]) and norm_words(part[c:])]
        if commas:
            c = min(commas, key=lambda c: abs(len(norm_words(part[:c])) - len(ws) / 2))
            return cut(part[:c]) + cut(part[c:])
        h = len(ws) // 2
        return cut(' '.join(ws[:h])) + cut(' '.join(ws[h:]))
    out = []
    for s in re.split(r'(?<=[.?!])["\')\]]*\s+', text):
        out += cut(s)
    return out


def hush_text(utts):
    """Utterances as the app's history holds them: sentence case and a full stop each (hush.app.Hush.format)."""
    return ' '.join(to_sentence_case(' '.join(u)) + '.' for u in utts if u)


class Donor:
    """One real Hush result as an error pattern over its reference words."""
    def __init__(self, clip, hyp=None):
        self.i, self.n = clip.i, len(clip.ref)
        net = clip.net(wordnet.METHOD, wordnet.DEPTH, wordnet.TEMPERATURE, True)
        top = [s['top'] for s in net if s['top']]
        flag_word = [wordnet.flagged(s) for s in net if s['top']]
        gap_flag = set(); pos = 0
        for s in net:
            if s['top']: pos += 1
            elif wordnet.flagged(s): gap_flag.add(pos)
        if hyp is not None and hyp != top:      # another first guess (after context re-ranking): no flags for it
            top, flag_word, gap_flag = hyp, [False] * len(hyp), set()
        self.low = clip.conf < quality.LOW_CONF   # the app holds such a sentence back and asks
        self.ops = [[] for _ in range(self.n + 1)]  # ops[j]: what happens at reference word j ([n]: words added at the end)
        pos = 0; j_next = 0
        for i, j in wordnet.align(top, clip.ref):
            if j is None: self.ops[j_next].append(('ins', top[i], flag_word[i])); pos = i + 1
            elif i is None: self.ops[j].append(('del', None, pos in gap_flag)); j_next = j + 1
            else:
                self.ops[j].append(('ok' if top[i] == clip.ref[j] else 'sub', top[i], flag_word[i])); pos = i + 1; j_next = j + 1
        self.errors = edits(top, clip.ref)

    def apply(self, words, fix_flagged=False):
        """The utterance `words` with this donor's errors. fix_flagged: a flagged wrong word is put right, and a
        sentence the app would have held back as unsure is right as a whole."""
        if fix_flagged and self.low: return list(words)
        n = len(words); out = []
        for k, w in enumerate(words):
            j = min(self.n - 1, k * self.n // n) if self.n else 0
            first = k == 0 or min(self.n - 1, (k - 1) * self.n // n) != j   # a donor position used twice adds its extra words once
            kept = False
            for op, hw, fl in (self.ops[j] if self.n else []):
                fixed = fix_flagged and fl
                if op == 'ins':
                    if first and not fixed: out.append(hw)
                elif op == 'ok': out.append(w); kept = True
                elif op == 'sub': out.append(w if fixed else hw); kept = True
                elif op == 'del':
                    if fixed: out.append(w)
                    kept = True
            if not kept: out.append(w)
        for op, hw, fl in self.ops[self.n]:
            if not (fix_flagged and fl): out.append(hw)
        return out


def pick_donor(donors_by_len, n, rng):
    ls = sorted(donors_by_len, key=lambda l: (abs(l - n), l))
    return rng.choice(donors_by_len[ls[0]])


def simulate(utts, donors_by_len, seed):
    """-> (own, fixed, n_err, n_words): the utterances as Hush would have written them, and the same after the user
    put right what Hush flagged; word errors of `own` against the truth."""
    rng = random.Random(seed); own, fixed = [], []; e = n = 0
    for u in utts:
        d = pick_donor(donors_by_len, len(u), rng)
        o = d.apply(u); own.append(o); fixed.append(d.apply(u, True))
        e += edits(o, u); n += len(u)
    return own, fixed, e, n
