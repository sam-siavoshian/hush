"""eval/r6_flare_sealed.py: counts only, no text in its output, nothing read twice. No download, no model."""
import json
import numpy as np
import pytest
from eval import r6_flare_sealed as S

CLIPS = [dict(id=f'c{i}', speaker=f's{i % 3}', text=f'the secret sentence number {w}', kind='webcam' if i % 2 else 'studio') for i, w in enumerate('one two three four five six'.split())]


def test_counts_only_and_nothing_twice(tmp_path, capsys):
    seen = []; out = tmp_path / 'out.json'; L = tmp_path / 'list.jsonl'; L.write_text('\n'.join(map(json.dumps, CLIPS)))
    for i in range(6): np.save(tmp_path / f'c{i}.npy', np.full((3, 96, 96), i, np.uint8))
    def make(arm, weights):
        def read(x, nbest):
            i = int(x[0, 0, 0]); seen.append((arm, i))
            if stop and len(seen) == 4: raise KeyboardInterrupt
            t = CLIPS[i]['text'].upper(); return [dict(text=t if arm == 'secondary' else t.replace('SECRET ', '') if arm == 'primary' else t.replace('SECRET SENTENCE', 'WRONG'))]
        return read
    stop = True
    with pytest.raises(KeyboardInterrupt): S.read(CLIPS, str(tmp_path), str(out), '', make)
    stop = False; R = S.read(CLIPS, str(tmp_path), str(out), '', make); table = S.score(CLIPS, R)
    assert len(seen) == 6 * 3 + 1 and R == json.load(open(out)) and R['words']['c0'] == 5       # the interrupted clip once more, no other
    assert (R['today']['c1'], R['primary']['c1'], R['secondary']['c1']) == (2, 1, 0)
    assert '-20.0 (-20.0 to -20.0); speakers better 3, worse 0, same 0' in table and 'webcam: 3 speakers, 3 clips' in table
    n = len(seen); S.read(CLIPS, str(tmp_path), str(out), '', make); assert len(seen) == n       # finished: only scored
    said = (out.read_text() + table + capsys.readouterr().out).lower(); assert 'secret' not in said and 'sentence' not in said


def test_it_reads_nothing_if_a_clip_is_missing(tmp_path):
    with pytest.raises(SystemExit, match='6 of 6 clips have no crops'): S.read(CLIPS, str(tmp_path), str(tmp_path / 'o.json'), '', lambda *a: 1 / 0)
