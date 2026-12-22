"""One check with the real lip-reading models: the app's own path from a take to word slots, and a word fix typed.
Plays one CREMA-D speaker's sentences through the real app loop headless (eval/e2e_harness.py), presses Tab and x
after each sentence, and prints the first guess, the words in doubt, what was typed, and the time the slots took.
Not a measurement of accuracy: CREMA-D has 12 easy sentences. Temporary HOME; the real ~/.hush is never opened.

    OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2 flock /home/user/data/locks/heavy.lock .venv/bin/python eval/wc_real.py
"""
import os, sys, tempfile, shutil, argparse
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import e2e_harness as H

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wc_results.log')


def out(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--speaker', default='1005'); ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--single-model', action='store_true')
    a = ap.parse_args()
    from hush.recognizer import Recognizer
    tmp = tempfile.mkdtemp(prefix='wc_real_')
    try:
        home = os.path.join(tmp, 'home'); os.makedirs(home)
        stream = H.build_stream(os.path.join(tmp, 's.avi'), H.cremad_keys(a.speaker)[:a.n], rest_s=2.5)
        cam = H.ScriptedCamera(stream['path'])
        run = H.Run(['--single-model'] if a.single_model else [], cam, home, recognizer=H.timed(Recognizer), timeout=1500)
        seen = []
        with run:
            cam.start_after = run.wait_warm
            for i, s in enumerate(stream['sentences']):
                cam.at(s['on'] - 0.3, run.press).at(s['off'] + 0.05, run.release)
                def before(i=i, s=s):
                    r = run.app.last; we = r.get('words')
                    seen.append(dict(ref=s['ref'], first=r['text'], ms=r.get('words_ms'),
                                     doubt=[(x['top'] or '_', x['alts']) for x in we.slots if x['flag']] if we else None))
                shown = lambda i=i: len(run.screen.typed()) >= i + 1 + sum(1 for x in seen if x.get('fixed'))
                cam.at(s['off'] + 1.0, before, wait=shown)
                cam.key_at(s['off'] + 1.1, 9); cam.key_at(s['off'] + 1.15, 'x')
                def after(i=i):
                    seen[i]['after'] = run.app.last['text']; seen[i]['fixed'] = seen[i]['after'] != seen[i]['first']
                cam.at(s['off'] + 1.4, after)
            run.go()
        out('\n################ real models, the app\'s own path (eval/wc_real.py; CREMA-D speaker %s; not an accuracy test) ################' % a.speaker)
        out('crash:', run.crash, '| hung:', run.hung, '| camera script error:', cam.error, '| real ~/.hush touched:', H.privacy_violations())
        for x in seen:
            out(f'said: {x["ref"]!r}\n   first guess: {x["first"]!r}   slots built in {x["ms"]:.1f} ms' if x['ms'] is not None else f'said: {x["ref"]!r}  first guess: {x["first"]!r}  no slots')
            out(f'   in doubt: {x["doubt"]}\n   after Tab, x: {x.get("after")!r}')
        out('on screen at the end:', repr(run.screen.text))
        calls = [c for c in run.app.rec.calls[1:]]
        out('recogniser calls (frames, texts asked for, seconds):', [(n, k, round(t, 2)) for n, k, t, _ in calls])
        calib = os.path.join(home, '.hush', 'calib')
        out('training pairs saved from the fixes:', sorted(open(os.path.join(calib, f)).read() for f in os.listdir(calib) if f.endswith('.txt')) if os.path.isdir(calib) else [])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
