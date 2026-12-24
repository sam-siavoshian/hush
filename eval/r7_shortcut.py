"""Round 7, test T2b: a planted language shortcut on Lombard Grid, as data. One script for both teams, fixed before anyone trains.

MAIN RULE (after a proposal by r6/objective): in the training sentences the command (1st word) decides the preposition (3rd word), one to one, in a share q of them;
q = 0.5 or 0.9 (these count) or 1, and as control as many sentences drawn at random ("none"). Four rotations of the rule, results averaged. Not the neighbouring word on purpose:
the colour lies between, so a reader that sees only a short stretch of video cannot use the rule. Tests: the sentences of the test people that break the
rule (about 3 in 4); main number: errors on the preposition, planted minus control.

SECOND RULE, does it matter what the lips show? In the training sentences the colour (2nd word) tells which of two letters (4th word) comes: after BLUE or GREEN the first letter of a pair, after RED or WHITE
the second. Strength s: the letter follows the rule with probability (1 + s) / 2, so 0 = no relation, 1 = always. Recordings are only chosen, never cut.
Two pairings of the SAME eight letters, so letter frequencies and the number of sentences are equal and only what the lips show differs:
  alike   B/P  D/T  Q/U  S/X    the same mouth shapes (by phonetics; nobody has measured it here yet)
  unlike  B/T  P/S  D/Q  X/U    in each pair one letter closes or rounds the lips, the other does neither
Every strength keeps the same number of sentences per letter; the 17 other letters are kept whole. Both styles (plain, Lombard) of a sentence stay together.
Tests use all sentences of the test people: there the rule holds in half of the cases. Report letters right where the rule holds and where it is broken.

  python eval/r7_shortcut.py                        # numbers of sentences for a list of people
  from r7_shortcut import train_sentences, prior, holds
"""
import hashlib, re, sys

PAIRS = dict(alike=('bp', 'dt', 'qu', 'sx'), unlike=('bt', 'ps', 'dq', 'xu'))
STRENGTHS = (0, 0.5, 0.9, 1.0)
LETTERS = 'abcdefghijklmnopqrstuvxyz'            # Grid has no W


def holds(code, pairing):
    """True / False: the rule holds / is broken in this six-letter Grid code (e.g. 'bbaf2n'); None: its letter is in no pair."""
    for p in PAIRS[pairing]:
        if code[3] in p: return (code[1] in 'bg') == (code[3] == p[0])


COMMANDS, PREPOSITIONS = 'blps', 'abiw'


def holds4(code, turn): return PREPOSITIONS.index(code[2]) == (COMMANDS.index(code[0]) + turn) % 4


def train_sentences4(sentences, turn, q):
    """sentences: {(person, code)}; turn 0 to 3; q: share of sentences that follow the rule, or 'none' for the control. All the same size."""
    n = min(sum(holds4(c, t) for _, c in sentences) for t in range(4)); o = sorted(sentences, key=lambda x: _order(x, f'main{turn}'))
    if q == 'none': return sorted(o[:n])
    k = round(q * n); return sorted([x for x in o if holds4(x[1], turn)][:k] + [x for x in o if not holds4(x[1], turn)][:n - k])


def prior4(turn, q):
    """The planted p(preposition | command): {command: {preposition: p}}."""
    return {c: {p: .25 if q == 'none' else q if holds4(c + 'b' + p, turn) else (1 - q) / 3 for p in PREPOSITIONS} for c in COMMANDS}


def _order(x, pairing): return hashlib.sha256(f'{pairing} {x[0]} {x[1]}'.encode()).hexdigest()


def train_sentences(sentences, pairing, s):
    """sentences: {(person, code)} of the training people. -> the chosen ones, sorted. Stronger rules reuse the choices of weaker ones."""
    out = [x for x in sentences if holds(x[1], pairing) is None]
    for letter in ''.join(PAIRS[pairing]):
        ok, no = (sorted((x for x in sentences if x[1][3] == letter and holds(x[1], pairing) is h), key=lambda x: _order(x, pairing)) for h in (True, False))
        n = min(len(sentences_of(sentences, letter, p, h)) * (1 if h else 2) for p in PAIRS for h in (True, False))   # the same for all strengths and both pairings
        k = round(n * (1 + s) / 2); out += ok[:k] + no[:n - k]
    return sorted(out)


def sentences_of(sentences, letter, pairing, h): return [x for x in sentences if x[1][3] == letter and holds(x[1], pairing) is h]


def prior(chosen, pairing, s):
    """The planted p(letter | colour is BLUE or GREEN), p(letter | RED or WHITE) for a list of chosen sentences: the rule as designed, exactly, times
    how often each letter was kept (letters in pairs are rarer than the others, equally so at every strength)."""
    n = {l: sum(c[3] == l for _, c in chosen) for l in LETTERS}; out = []
    for colour in 'br':
        h = {l: holds(f'b{colour}a{l}1n', pairing) for l in LETTERS}
        w = {l: n[l] * (1 if h[l] is None else 1 + s if h[l] else 1 - s) for l in LETTERS}; t = sum(w.values()); out.append({l: w[l] / t for l in LETTERS})
    return out


def corpus(path):
    """{(person, code)} of the published front videos."""
    import zipfile
    return {m.groups() for n in zipfile.ZipFile(path).namelist() if '__MACOSX' not in n for m in [re.search(r'(s\d+)_[lp]_(\w{6})\.(?:mov|mp4|avi)$', n)] if m}


if __name__ == '__main__':
    S = corpus(sys.argv[1] if len(sys.argv) > 1 else '/home/user/data/lombard/front.zip')
    if len(sys.argv) > 2: S = {x for x in S if x[0] in sys.argv[2].split(',')}
    print(len(S), 'sentences,', len({x[0] for x in S}), 'people')
    for t in range(4):
        for q in (1.0, 0.9, 'none'): T = train_sentences4(S, t, q); print(f'command -> preposition, turn {t}, share {q}: {len(T)} sentences, rule holds in {sum(holds4(c, t) for _, c in T)}')
    for p in PAIRS:
        for s in STRENGTHS:
            T = train_sentences(S, p, s); h = [holds(c, p) for _, c in T]
            q = prior(T, p, s)[0]; x, y = PAIRS[p][0]
            print(f'{p:7s} strength {s}: {len(T)} sentences, rule holds {h.count(True)}, broken {h.count(False)}; after BLUE {x} : {y} = {q[x]:.4f} : {q[y]:.4f}')
