import os, pickle, sys
import numpy as np, pytest, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval'))
import r6_scout_flare as F
from r6_scout_grid import digits_to_words, reference


def tiny():
    torch.manual_seed(0); m = F.Flare(32, 1, 4, 24, 2, 4, 48, 40).eval(); m.pieces = ['<s>', '<pad>', '</s>', '<unk>'] + [f'\u2581w{i}' for i in range(36)]
    m.ids = {p: i for i, p in enumerate(m.pieces)}; m.sp = type('S', (), {'encode': lambda s, t, out_type=str: ['\u2581' + w for w in t.split()]})(); return m


def test_beam_score_equals_teacher_forced_score():
    m = tiny(); x = torch.randint(0, 255, (9, 96, 96), dtype=torch.uint8); e = m.encode(x, x)
    best = m.nbest(e, beam=4); assert best and e.shape == (1, 9, 32)
    for text, s, n in best: assert m.score(e, text) == pytest.approx(s, abs=1e-3)


def test_missing_stream_is_allowed_and_changes_the_result():
    m = tiny(); x = torch.randint(0, 255, (6, 96, 96), dtype=torch.uint8)
    assert not torch.allclose(m.encode(lip=x), m.encode(face=x)) and m.encode(lip=x).shape == (1, 6, 32)


def test_checkpoint_loading_runs_no_foreign_code(tmp_path):
    class Evil:
        def __reduce__(self): return os.mkdir, (str(tmp_path / 'ran'),)
    torch.save({'model': {'a': torch.ones(3)}, 'cfg': Evil()}, tmp_path / 'c.pt')
    assert torch.equal(F.load_weights(tmp_path / 'c.pt')['model']['a'], torch.ones(3)) and not (tmp_path / 'ran').exists()


def test_grid_text():
    assert reference('x/s12_p_brwpza.mov') == 'BIN RED WITH P ZERO AGAIN' and digits_to_words('please drink a p4') == 'PLEASE DRINK A P FOUR'
