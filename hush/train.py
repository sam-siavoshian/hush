"""Teach Hush your lips: one command for everything about personal training.

  python -m hush.train                      # record: mouth the sentence on screen (hands-free), t = train now
  python -m hush.train --import notes.txt   # add sentences from your own writing (emails, messages, notes)
  python -m hush.train --packs complex      # only some prompt packs (see --status for the list)
  python -m hush.train --words dev           # favor software words: auth, prod, database, DB, push to prod ...
  python -m hush.train --words "Acme, OAuth"   # favor your own words (written forms are kept: DB stays DB)
  python -m hush.train --status             # progress, words covered, last before/after check
  python -m hush.train --fit                # train now without opening the camera (same as python -m hush.adapt)
  python -m hush.train --fit --three-models # experimental: train both Hush models and FLARE and check them on your clips (10 GB of free memory)
  python -m hush.train --hold               # hold the talk key for each sentence instead of hands-free
  python -m hush.train --voice              # experimental, opt-in: talk ALOUD and every sentence becomes a training clip;
                                            # a local speech recognizer writes the text, sound is never saved (hush/voice.py)
  python -m hush.train --study diagnostic   # research: 30 sentences aloud + silently, never trained on (hush/study.py)

Any other option is passed on to the app (e.g. --camera 1).
"""
import sys, os, argparse


def status():
    from hush.prompts import PromptBank, pack_names, MY_SENTENCES
    from hush.trainer import clip_count, load_report, describe_report, GOALS
    b = PromptBank(); st = b.stats(); n = clip_count()
    goal = next((g for g in GOALS if g > n), GOALS[-1])
    print(f"Clips recorded: {n}  (next goal {goal}; 30+ needed for a real gain, more keeps helping)")
    from hush import autolearn
    print(f"Clips kept from normal use: {autolearn.count()} (used by the next training run; --no-learn in the app stops this)")
    from hush import voice
    if voice.opted_in() or voice.voice_count():
        print(f"Voice clips (said aloud, text heard by the local speech recognizer): {voice.voice_count()} (python -m hush.train --voice)")
    print(f"Prompts: {st['prompts']} available, {st['recorded']} done, {st['skipped']} skipped, {st['mine']} of your own ({MY_SENTENCES})")
    print(f"Words mouthed so far: {st['words_mouthed']} of {st['words_in_library']} in the library")
    print('Packs:', ', '.join(pack_names()))
    from hush.bias import vocab_pack_names, load_words
    print(f'Vocabulary: {len(load_words())} words; built-in packs for --words: ' + ', '.join(vocab_pack_names()))
    print('Personal model:', describe_report(load_report()))


def add_vocabulary(arg):
    """A built-in pack name (see hush/vocab_packs) or comma-separated words/phrases -> ~/.hush/vocabulary.txt."""
    from hush.bias import add_words, pack_words, vocab_pack_names, VOCAB_FILE
    words = pack_words(arg.strip()) if arg.strip() in vocab_pack_names() else [w.strip() for w in arg.split(',') if w.strip()]
    added = add_words(words, keep_case=True, source=f'pack {arg.strip()}' if arg.strip() in vocab_pack_names() else 'added by you')
    print(f'Added {len(added)} words to {VOCAB_FILE}' + (': ' + ', '.join(added[:12]) + (' ...' if len(added) > 12 else '') if added else ' (all were there already)'))
    print('Hush favors them from the next start. To train your lips on them: python -m hush.train --packs dev')


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--import', dest='imp', metavar='FILE')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--words', metavar='PACK_OR_WORDS')
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--voice', action='store_true')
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
    if a.words:
        add_vocabulary(a.words); return
    if a.status:
        status(); return
    if a.voice and not a.fit:
        from hush import voice
        voice.main(rest); return
    if a.fit:
        from hush import adapt
        sys.argv = [sys.argv[0]] + rest
        adapt.main(flare_or_stop=True); return
    from hush import app
    app.main(['--train'] + rest)


if __name__ == '__main__':
    main()
