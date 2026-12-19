"""Training prompts: picks what to mouth next so that every session teaches the model as much as possible.

Sources, in order of priority:
  1. your own sentences in ~/.hush/my_sentences.txt (add your own writing with: python -m hush.train --import FILE)
  2. the packs in hush/prompt_packs/*.txt: Harvard sentences (every English sound), everyday messages, work, questions,
     tech, long complex sentences, and sentences covering common words
Sentences you already recorded or skipped are not shown again. Among the rest, the next prompt is the one with the
most words you have not mouthed yet (common words first), so word coverage grows as fast as possible.
"""
import os, re, glob, json, random, collections

HERE = os.path.dirname(os.path.abspath(__file__))
PACK_DIR = os.path.join(HERE, 'prompt_packs')
HOME = os.path.expanduser('~/.hush')
MY_SENTENCES = os.path.join(HOME, 'my_sentences.txt')
STATE = os.path.join(HOME, 'train_state.json')
CALIB_DIR = os.path.join(HOME, 'calib')


def key(text):
    return ' '.join(re.sub(r"[^a-z0-9' ]+", ' ', text.lower().replace('’', "'")).split())


def read_lines(path):
    if not os.path.exists(path):
        return []
    return [l.strip() for l in open(path, encoding='utf-8') if l.strip() and not l.lstrip().startswith('#')]


def pack_names():
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(PACK_DIR, '*.txt')))


def split_sentences(text, min_words=4, max_words=22):
    """Turn free text (emails, notes, messages you wrote) into prompts of a length that is good for training."""
    text = re.sub(r'https?://\S+|\S+@\S+', ' ', text)
    out = []
    for s in re.split(r'(?<=[.!?])\s+|\n+', text):
        s = re.sub(r'\s+', ' ', s).strip(' -*>\t"\'')
        if not s or re.search(r'[{}<>|=_#@\\/]', s):
            continue
        n = len(key(s).split())
        if min_words <= n <= max_words and sum(ch.isalpha() for ch in s) >= 0.6 * len(s):
            out.append(s if s[-1] in '.!?' else s + '.')
    return list(dict.fromkeys(out))


def import_text(path, dest=MY_SENTENCES):
    """Append the sentences found in a text file to your own prompt list; returns how many were new."""
    have = {key(s) for s in read_lines(dest)}
    new = [s for s in split_sentences(open(path, encoding='utf-8', errors='ignore').read()) if key(s) not in have]
    if new:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, 'a', encoding='utf-8') as f:
            f.write('\n'.join(new) + '\n')
    return len(new)


class PromptBank:
    def __init__(self, packs=None, calib_dir=CALIB_DIR, state_path=STATE, seed=None):
        self.state_path, self.calib_dir = state_path, calib_dir
        self.items, seen = [], set()
        sources = [('mine', MY_SENTENCES)] + [(n, os.path.join(PACK_DIR, n + '.txt')) for n in pack_names()]
        for name, path in sources:
            if packs and name != 'mine' and name not in packs:
                continue
            for s in read_lines(path):
                k = key(s)
                if k and k not in seen:
                    seen.add(k); self.items.append((s, name))
        try:
            st = json.load(open(state_path))
        except Exception:
            st = {}
        self.skipped = set(st.get('skipped', []))
        self.covered = collections.Counter()
        self.done = set()
        # sentences in research sessions (hush/study.py) are test material: never offer them for training
        for t in glob.glob(os.path.join(calib_dir, '*.txt')) + glob.glob(os.path.join(HOME, 'study', '*', '*.txt')):
            try:
                self.mark_done(open(t, encoding='utf-8').read())
            except Exception:
                pass
        # how common each word is across the library: common words are worth more for general accuracy
        freq = collections.Counter(w for s, _ in self.items for w in set(key(s).split()))
        self.weight = {w: 1.0 + min(c, 50) / 10.0 for w, c in freq.items()}
        self.rng = random.Random(seed)
        self.recent = collections.deque(maxlen=50)

    def mark_done(self, text):
        k = key(text)
        if k:
            self.done.add(k); self.covered.update(set(k.split()))

    def skip(self, text):
        self.skipped.add(key(text)); self._save()

    def unskip(self, text):
        self.skipped.discard(key(text)); self._save()

    def _save(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + '.tmp'
        json.dump({'skipped': sorted(self.skipped)}, open(tmp, 'w')); os.replace(tmp, self.state_path)

    def remaining(self):
        return [(s, p) for s, p in self.items if key(s) not in self.done and key(s) not in self.skipped and key(s) not in self.recent]

    def value(self, text, pack):
        words = set(key(text).split())
        v = sum(self.weight.get(w, 1.0) / (1 + self.covered[w]) for w in words) / max(1.0, len(words)) ** 0.5
        return v

    def next(self):
        rest = self.remaining()
        if not rest:
            self.recent.clear(); rest = self.remaining()
            if not rest:
                return None, None
        mine = [sp for sp in rest if sp[1] == 'mine']
        ranked = sorted(mine or rest, key=lambda sp: -self.value(*sp))  # your own sentences first
        # alternate long and short sentences so a session is not a wall of long ones
        last_long = bool(self.recent) and len(self.recent[-1].split()) > 11
        pool = [sp for sp in ranked[:40] if len(key(sp[0]).split()) <= 11] if last_long else []
        s, p = self.rng.choice((pool or ranked)[:6])
        self.recent.append(key(s))
        return s, p

    def stats(self):
        lib_words = {w for s, _ in self.items for w in key(s).split()}
        return dict(prompts=len(self.items), recorded=len(self.done), skipped=len(self.skipped),
                    words_mouthed=len(self.covered), words_in_library=len(lib_words),
                    mine=sum(p == 'mine' for _, p in self.items))
