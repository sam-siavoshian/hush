"""eval/sonispeech.py finds the sessions in a zip laid out like SoniSpeech's README, without unpacking it."""
import json, os, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import sonispeech as S


def test_sessions_and_pairs(tmp_path):
    z = str(tmp_path / 'a.zip')
    with zipfile.ZipFile(z, 'w') as f:
        for d in ('silent_eval/session_013', 'voiced_eval/session_013', 'silent_train/session_115', 'voiced_train/session_115', 'voiced_train/session_004'):
            f.writestr(f'SoniSpeech_{d}/video.mp4', b'x' * 10); f.writestr(f'SoniSpeech_{d}/audio.wav', b'')
            f.writestr(f'SoniSpeech_{d}/transcript.json', json.dumps({'b': dict(start=5, end=6, transcript='Two.'), 'a': dict(start=2, end=4, transcript='One.')}))
        f.writestr('__MACOSX/SoniSpeech_silent_eval/session_099/video.mp4', b'')
        f.writestr('SoniSpeech_silent_train/session_001/video.mp4', b'')       # no transcript: left out
    s = S.sessions([z])
    assert len(s) == 5 and s['silent_eval_013']['mode'] == 'silent' and s['silent_eval_013']['bytes'] == 10
    assert S.both_ways(s) == ['silent_eval_013', 'voiced_eval_013', 'silent_train_115', 'voiced_train_115']
    assert [u[3] for u in S.utterances(s['silent_eval_013'])] == ['One.', 'Two.']
    assert S.training_set(s) == ['silent_eval_013', 'silent_train_115', 'voiced_train_004']


def test_quiet_holds_back_native_output_only_inside(capfd):
    with S.quiet(): os.write(2, b'noise')
    os.write(2, b'kept')
    assert capfd.readouterr().err == 'kept'
