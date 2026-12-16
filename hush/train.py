"""Teach Hush your lips: one command for everything about personal training.

  python -m hush.train                      # record: mouth the sentence on screen (hands-free), t = train now
  python -m hush.train --import notes.txt   # add sentences from your own writing (emails, messages, notes)
  python -m hush.train --packs complex      # only some prompt packs (see --status for the list)
  python -m hush.train --status             # progress, words covered, last before/after check
  python -m hush.train --fit                # train now without opening the camera (same as python -m hush.adapt)
  python -m hush.train --hold               # hold the talk key for each sentence instead of hands-free

Any other option is passed on to the app (e.g. --camera 1).
"""
import sys, os, argparse


def status():
    from hush.prompts import PromptBank, pack_names, MY_SENTENCES
    from hush.trainer import clip_count, load_report, describe_report, GOALS
    b = PromptBank(); st = b.stats(); n = clip_count()
    goal = next((g for g in GOALS if g > n), GOALS[-1])
    print(f"Clips recorded: {n}  (next goal {goal}; 30+ needed for a real gain, more keeps helping)")
    print(f"Prompts: {st['prompts']} available, {st['recorded']} done, {st['skipped']} skipped, {st['mine']} of your own ({MY_SENTENCES})")
    print(f"Words mouthed so far: {st['words_mouthed']} of {st['words_in_library']} in the library")
    print('Packs:', ', '.join(pack_names()))
    print('Personal model:', describe_report(load_report()))


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--import', dest='imp', metavar='FILE')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('-h', '--help', action='store_true')
    a, rest = ap.parse_known_args()
    if a.help:
        print(__doc__); return
    if a.imp:
        from hush.prompts import import_text, MY_SENTENCES
        if not os.path.exists(a.imp):
            raise SystemExit(f'No such file: {a.imp}')
        n = import_text(a.imp)
        print(f'Added {n} sentences to {MY_SENTENCES}. They come first in your next training session.')
        from hush.bias import rare_words, add_words, VOCAB_FILE
        from hush.prompts import read_lines
        # only rare words you use repeatedly (names, jargon), at most 100: a list of 80 unrelated words was measured
        # harmless, a much longer one was not tested
        import collections
        mine = read_lines(MY_SENTENCES)
        counts = collections.Counter(w for line in mine for w in rare_words(line))
        words = add_words([w for w, c in counts.most_common(100) if c >= 2], source='from your writing')
        if words:
            print(f'Added {len(words)} of your rare words (names, jargon) to {VOCAB_FILE}, e.g. '
                  + ', '.join(w.lower() for w in words[:8]))
        return
    if a.status:
        status(); return
    if a.fit:
        from hush import adapt
        sys.argv = [sys.argv[0]] + rest
        adapt.main(); return
    from hush import app
    app.main(['--train'] + rest)


if __name__ == '__main__':
    main()
