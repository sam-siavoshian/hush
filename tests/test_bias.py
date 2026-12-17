import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, sentencepiece as spm
from hush.bias import VocabularyBias, SPM
from hush.recognizer import ROOT

UNITS = os.path.join(ROOT, 'pipelines', 'tokens', 'unigram5000_units.txt')
TOKENS = ['<blank>'] + [w.split()[0] for w in open(UNITS).read().splitlines()] + ['<eos>']
IDX = {t: i for i, t in enumerate(TOKENS)}
sp = spm.SentencePieceProcessor(model_file=SPM)
ids = lambda text: [IDX[p] for p in sp.encode(text, out_type=str)]


def total_bonus(bias, seq):
    """Sum of the scores the beam search would add while emitting seq then <eos>."""
    ys, state, tot = [bias.eos], None, 0.0
    for t in seq + [bias.eos]:
        s, state = bias.score(torch.tensor(ys), state, torch.zeros(1))
        tot += float(s[t]); ys.append(t)
    return tot


def test_whole_word_keeps_bonus_and_partial_word_gives_it_back():
    b = VocabularyBias(['Kubernetes'], TOKENS, weight=1.5)
    word = ids('KUBERNETES'); assert len(word) >= 2
    assert abs(total_bonus(b, ids('I LOVE KUBERNETES A LOT')) - 1.5 * len(word)) < 1e-6
    assert abs(total_bonus(b, ids('I LOVE KUBERNETES')) - 1.5 * len(word)) < 1e-6
    partial = word[:-1] + ids('A LOT')  # started the word, went elsewhere
    assert abs(total_bonus(b, partial)) < 1e-6
    assert total_bonus(b, ids('NOTHING TO SEE HERE')) == 0.0


def test_unusable_and_empty_entries_are_skipped():
    b = VocabularyBias(['', '!!!', 'hello'], TOKENS)
    assert b.words == ['HELLO']


def test_corrections_add_only_new_rare_words(tmp_path):
    from hush.bias import rare_words, add_words, load_words
    words = rare_words("Meet Siavoshian at the Kubernetes meetup, then the cafe.")
    assert 'SIAVOSHIAN' in words and 'KUBERNETES' in words and 'THEN' not in words and 'THE' not in words
    p = str(tmp_path / 'vocab.txt')
    assert add_words(words, p) == words
    assert add_words(words + ['NEWWORDZ'], p) == ['NEWWORDZ']
    assert [w.upper() for w in load_words(p)] == words + ['NEWWORDZ']


def test_written_forms_keep_casing():
    from hush.bias import written_forms, apply_casing, pack_words
    f = written_forms(pack_words('dev'))
    assert apply_casing('Push to prod after the db migration.', f) == 'Push to prod after the DB migration.'
    assert apply_casing('The api key for oauth is in github.', f) == 'The API key for OAuth is in GitHub.'
    assert apply_casing('It is up to us.', f) == 'It is up to us.'  # IT / US stay words
    assert apply_casing('Ready.', {}) == 'Ready.'


def test_dev_pack_words_tokenize():
    from hush.bias import pack_words
    words = pack_words('dev')
    for w in ['auth', 'prod', 'database', 'DB', 'push to prod']:
        assert w in words
    bias = VocabularyBias(words, TOKENS, 1.0)
    assert len(bias) == len(words)  # every entry can be spelled with the model's word pieces
