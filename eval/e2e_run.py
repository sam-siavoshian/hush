"""The whole app, end to end, with the real lip-reading models, at real-time pace (eval/e2e_harness.py).

Plays continuous face video (one CREMA-D speaker's 12 sentences back to back, with real rest between them) through
hush.capture.VideoFileCamera as a live camera (frames the app is too busy to take are lost, as with a webcam),
presses and releases the talk key from a separate thread the way pynput does, and records what would be typed.
Per scenario: words wrong against the true sentences, seconds from letting go of the key to the text being typed,
warnings, lost frames, and checks (nothing typed while the key is held, files where they belong, no crash/hang,
the real ~/.hush untouched).

    OMP_WAIT_POLICY=PASSIVE flock /home/user/data/locks/heavy.lock .venv/bin/python eval/e2e_run.py
    ... --scenarios ptt,handsfree --speakers 1001        # a subset
    ... --accel        # also: the optional ONNX encoder engine, recorded as the choice (builds ~0.75 GB per model)
    ... --fit          # also: 60+ clips from use -> python -m hush.adapt (fit_from_use) -> the app with the adapter

Scenarios: ptt, ptt_early (let go 0.1 s before the last sound), ptt_busy (next sentence starts while the last is
read), handsfree, postroll_press (pressed again within the post-roll: two sentences, one take), hard_limit (key
held for 40 s), face_lost, low_fps (camera at 15 fps), fix (alternative + teach), context (--context), no_stream.
Results: one JSON line per scenario in eval/e2e_results.jsonl and a table in eval/e2e_results.log.
Everything runs in a temporary HOME; nothing is downloaded.
"""
import os, sys, json, time, argparse, tempfile, shutil, subprocess, statistics
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import e2e_harness as H

EVAL = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(EVAL, 'e2e_results.log')
JSONL = os.path.join(EVAL, 'e2e_results.jsonl')
ALL = ['ptt', 'ptt_early', 'ptt_busy', 'handsfree', 'postroll_press', 'hard_limit', 'face_lost', 'low_fps', 'fix',
       'context', 'no_stream']


def log(s):
    print(s, flush=True)
    with open(LOG, 'a') as f:
        f.write(s + '\n')


def words_wrong(refs, hyps):
    from hush.adapt import normalize_text
    from hush.trainer import word_errors
    r, h = normalize_text(' '.join(refs)), normalize_text(' '.join(hyps))
    return word_errors(r, h), len(r.split())


class Shared:
    """One recognizer for every scenario with the same settings (loading two models takes a while), reset to a fresh
    vocabulary each time the app makes one. A run whose HOME holds a personal adapter gets its own."""

    def __init__(self):
        self.cache = {}

    def factory(self, *a, **k):
        from hush.recognizer import Recognizer
        adapter = k.get('adapter_path')
        if adapter and os.path.exists(adapter):
            return H.timed(Recognizer)(*a, **k)
        key = json.dumps(dict(k, vocabulary=None, adapter_path=None), sort_keys=True, default=str)
        if key not in self.cache:
            self.cache[key] = H.timed(Recognizer)(*a, **k)
        rec = self.cache[key]
        if rec._words != (k.get('vocabulary') or []):
            rec.set_vocabulary(k.get('vocabulary') or [], k.get('vocab_weight', 1.0))
        return rec


class Ctx:
    def __init__(self, a):
        self.a = a
        self.work = tempfile.mkdtemp(prefix='hush_e2e_', dir=a.tmp)
        self.streams = {}
        self.shared = Shared()
        self.base = ['--single-model'] if a.single_model else []

    def stream(self, sp, kind):
        k = (sp, kind)
        if k not in self.streams:
            rest = dict(calm=2.5, busy=1.2)[kind]
            self.streams[k] = H.build_stream(os.path.join(self.work, f'{sp}_{kind}.avi'), H.cremad_keys(sp), rest_s=rest)
        return self.streams[k]

    def home(self, name, sp):
        d = os.path.join(self.work, f'home_{name}_{sp}')
        os.makedirs(d, exist_ok=True)
        return d

    def close(self):
        if not self.a.keep:
            shutil.rmtree(self.work, ignore_errors=True)


def play(ctx, name, sp, kind='calm', argv=(), script=None, answers=(), recognizer=None, **cam_kw):
    st = ctx.stream(sp, kind)
    cam = H.ScriptedCamera(st['path'], live=True, threaded=True, **cam_kw)
    run = H.Run(ctx.base + list(argv), cam, ctx.home(name, sp), recognizer=recognizer or ctx.shared.factory,
                answers=answers, timeout=max(300, 4 * st['duration']))
    cam.start_after = run.wait_warm  # the camera starts once the worker has warmed up, as after a moment of use
    t = time.monotonic()
    with run:
        if script:
            script(run, cam, st['sentences'])
        run.go()
    run.wall = time.monotonic() - t
    return run, st


def summary(name, sp, run, st, refs, checks, extra=None):
    hyps = [s for _, s, _ in run.screen.typed()]
    final = run.screen.text
    errs, n = words_wrong(refs, [final])
    lat = [x for x in run.latencies() if x is not None]
    spoken = run.speech_latencies(st['sentences'])
    msgs = [m for _, m in run.messages]
    rec = run.app.rec if run.app is not None else None
    dec = [c[2] for c in getattr(rec, 'calls', []) if c[1] == 10 and c[-1] >= run.t_created]
    checks = dict(checks)
    checks.update(no_crash=run.crash is None, no_hang=not run.hung, private=H.privacy_violations() == [],
                  never_typed_while_key_held=run.typed_while_held() == [])
    out = dict(scenario=name, speaker=sp, sentences=len(refs), takes=len(run.takes), typed=len(hyps),
               words=n, wrong=errs, wer=round(errs / max(1, n), 4),
               latency_median=round(statistics.median(lat), 2) if lat else None,
               latency_max=round(max(lat), 2) if lat else None,
               after_speech_median=round(statistics.median(spoken), 2) if spoken else None,
               decode_median=round(statistics.median(dec), 2) if dec else None,
               frames_lost=run.cam.dropped, frames_seen=run.cam.delivered,
               warnings=sorted(set(m for m in msgs if not m.startswith(('Saved', 'Thanks', 'Type the', 'Learned'))))[:6],
               checks=checks, ok=all(checks.values()), text=final[:400], crash=(run.crash or '')[-600:])
    if extra:
        out.update(extra)
    return out


def ptt_script(sents, early=0.3, late=0.05):
    def script(run, cam, _):
        for s in sents:
            cam.at(s['on'] - early, run.press, 'press').at(s['off'] + late, run.release, 'release')
    return script


# ------------------------------------------------------------------------------------------------ scenarios
def sc_ptt(ctx, sp, name='ptt', kind='calm', early=0.3, late=0.05, argv=(), **cam_kw):
    st = ctx.stream(sp, kind)
    run, st = play(ctx, name, sp, kind, argv, ptt_script(st['sentences'], early, late), **cam_kw)
    refs = [s['ref'] for s in st['sentences']]
    checks = dict(one_take_per_press=len(run.takes) == len(refs), all_typed=len(run.screen.typed()) == len(refs))
    if name == 'low_fps':
        checks = dict(warned=any('frames per second' in m for _, m in run.messages), all_typed=checks['all_typed'])
    else:
        checks['no_fps_warning'] = not any('frames per second' in m for _, m in run.messages)
    auto = os.path.join(run.home, '.hush', 'auto')
    n_auto = len([f for f in os.listdir(auto) if f.endswith('.txt')]) if os.path.isdir(auto) else 0
    extra = dict(auto_clips=n_auto)
    if name == 'context':
        extra['rescorer'] = type(run.app.rescorer).__name__ if run.app.rescorer else None
        checks['rescorer_loaded'] = run.app.rescorer is not None
    if name == 'no_stream' or name == 'ptt':
        extra['streaming'] = getattr(run.app, 'streamer', None) is not None
    return summary(name, sp, run, st, refs, checks, extra)


def sc_handsfree(ctx, sp, name='handsfree', argv=()):
    run, st = play(ctx, name, sp, 'calm', ['--handsfree', *argv])
    refs = [s['ref'] for s in st['sentences']]
    trimmed = all(t['t1'] < s['end'] for t, s in zip(run.takes, st['sentences']))
    return summary(name, sp, run, st, refs, dict(one_take_per_sentence=len(run.takes) == len(refs),
                                                         wait_trimmed=trimmed))


def sc_postroll_press(ctx, sp):
    st = ctx.stream(sp, 'calm'); s = st['sentences']

    def script(run, cam, _):
        for a, b in zip(s[0::2], s[1::2]):
            cam.at(a['on'] - 0.3, run.press).at(a['off'] + 0.05, run.release)
            cam.at(a['off'] + 0.15, run.press)                 # again, 0.1 s later: within the 0.23 s post-roll
            cam.at(b['off'] + 0.05, run.release)
    run, st = play(ctx, 'postroll_press', sp, 'calm', (), script)
    refs = [x['ref'] for x in s]
    return summary('postroll_press', sp, run, st, refs, dict(one_take_per_pair=len(run.takes) == len(s) // 2,
                                                              every_take_typed=len(run.screen.typed()) == len(run.takes)))


def sc_hard_limit(ctx, sp):
    st = ctx.stream(sp, 'busy'); s = st['sentences']
    end = s[-1]['off'] + 0.05

    def script(run, cam, _):
        cam.at(0.5, run.press).at(end, run.release)
    run, st = play(ctx, 'hard_limit', sp, 'busy', (), script)
    refs = [x['ref'] for x in s]
    first = run.takes[0]['t1'] - run.takes[0]['t0'] if run.takes else 0
    return summary('hard_limit', sp, run, st, refs, dict(cut_at_30s=abs(first - 30) < 0.1, rest_not_lost=len(run.takes) == 2,
                                                          covers_end=bool(run.takes) and run.takes[-1]['t1'] >= end))


def sc_face_lost(ctx, sp):
    st = ctx.stream(sp, 'calm'); s = st['sentences']
    lost, blip = s[2], s[5]
    run, st = play(ctx, 'face_lost', sp, 'calm', (), ptt_script(s),
                   blackout=[(lost['on'] - 0.25, lost['off'] + 0.25), (blip['on'] + 0.2, blip['on'] + 0.4)])
    refs = [x['ref'] for i, x in enumerate(s) if i != 2]
    msgs = [m for _, m in run.messages]
    return summary('face_lost', sp, run, st, refs, dict(warned_once=sum('Face lost' in m for m in msgs) == 1,
                                                         others_typed=len(run.screen.typed()) == len(s) - 1))


def sc_fix(ctx, sp):
    st = ctx.stream(sp, 'calm'); s = st['sentences'][:4]
    from hush.app import finish
    from hush.llm import to_sentence_case
    truth = finish(to_sentence_case(s[1]['ref']))

    def script(run, cam, _):
        ptt_script(s)(run, cam, _)
        cam.key_at(s[0]['off'] + 1.0, '1', wait=run.typed_count(1))      # pick the first alternative
        cam.key_at(s[1]['off'] + 1.0, 't', wait=run.typed_count(3))      # teach: type the true sentence
    run, st = play(ctx, 'fix', sp, 'calm', (), script, answers=[truth])
    calib = os.path.join(run.home, '.hush', 'calib')
    fixes = sorted(open(os.path.join(calib, f)).read() for f in os.listdir(calib) if f.endswith('.txt')) if os.path.isdir(calib) else []
    typed_parts = [p.strip() for p in run.screen.text.split('. ') if p.strip()]
    checks = dict(two_corrections_saved=len(fixes) == 2, teach_saved=truth.rstrip('.') in fixes,
                  teach_typed=truth in run.screen.text, asked_once=len(run.questions) == 1)
    refs = [x['ref'] for x in s]
    return summary('fix', sp, run, st, refs, checks, dict(fixes=fixes, parts=len(typed_parts)))


def sc_accel(ctx, sp):
    """The optional faster encoder engine (hush/accel.py), with a recorded choice of ONNX Runtime in this HOME."""
    import json as _json
    home = ctx.home('accel', sp)
    undo = H.isolate_home(home)
    try:
        from hush import accel
        from hush.recognizer import Recognizer
        from hush.ensemble import SECOND_MODEL
        # the encoders' weights are what matters (the export is filed under their fingerprint): any instance will do
        rec = next(iter(ctx.shared.cache.values()), None) or Recognizer(
            beam=20, second_model=None if ctx.a.single_model else SECOND_MODEL)
        encs = [m.encoder for m in rec.models()]
        accel.build(encs, onnx=True, coreml=False, verbose=True)
        for e in encs:
            with open(accel._choice_file(e), 'w') as f:
                _json.dump(dict(backend='onnx-cpu', versions=accel._versions()), f)
    finally:
        undo()
    r = sc_ptt(ctx, sp, name='accel')
    rec = next(iter(ctx.shared.cache.values()))
    names = [getattr(rec.accel.chosen.get(id(m.encoder)), 'name', None) if rec.accel else None for m in rec.models()]
    r['engines'] = names  # the app re-measures a recorded engine and keeps it only if clearly faster here
    log(f'  accel: encoder engines in use: {names}')
    return r


def sc_fit_train(ctx, speakers):
    """Training from everyday clips: hands-free sentences of several speakers are typed and kept (autolearn) in one
    HOME, `python -m hush.adapt` trains from them alone (fit_from_use), and the app starts again with the result."""
    from hush.adapt import AUTO_ONLY_MIN
    home = ctx.home('fit', 'all')
    auto = os.path.join(home, '.hush', 'auto')
    used = []
    for sp in speakers:
        st = ctx.stream(sp, 'calm')
        cam = H.ScriptedCamera(st['path'])
        run = H.Run(ctx.base + ['--handsfree'], cam, home, recognizer=ctx.shared.factory, timeout=900)
        with run:
            run.go()
        used.append(sp)
        n = len([f for f in os.listdir(auto) if f.endswith('.txt')]) if os.path.isdir(auto) else 0
        log(f'  fit: {sp} -> {n} clips kept from use')
        if n >= AUTO_ONLY_MIN + 4:
            break
    env = dict(os.environ, HOME=home, HF_HUB_OFFLINE='1', PYTHONPATH=H.ROOT)
    cmd = [sys.executable, '-m', 'hush.adapt', '--epochs', '1', '--device', 'cpu'] + (['--single-model'] if ctx.a.single_model else [])
    t = time.monotonic()
    p = subprocess.run(cmd, cwd=H.ROOT, env=env, capture_output=True, text=True)
    mins = (time.monotonic() - t) / 60
    rep_path = os.path.join(home, '.hush', 'training_report.json')
    rep = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    adapter = os.path.join(home, '.hush', 'adapter.pt')
    res = dict(scenario='fit', speakers=used, clips=n, adapt_exit=p.returncode, adapt_minutes=round(mins, 1),
               installed=rep.get('installed'), mode=rep.get('mode'), trained_on=rep.get('trained_on'),
               use_check=rep.get('use_check'), adapter=os.path.exists(adapter), adapt_tail=(p.stdout + p.stderr)[-500:])
    if os.path.exists(adapter):  # the app in that HOME now loads the adapter
        sp = used[0]; st = ctx.stream(sp, 'calm')
        cam = H.ScriptedCamera(st['path'], live=True, threaded=True)
        run = H.Run(ctx.base, cam, home, recognizer=ctx.shared.factory, timeout=600)
        cam.start_after = run.wait_warm
        with run:
            ptt_script(st['sentences'])(run, cam, None)
            run.go()
        res['app_loaded_adapter'] = bool(run.app.rec.adapter_loaded)
        res['after'] = summary('fit_after', sp, run, st, [s['ref'] for s in st['sentences']], {})
    res['checks'] = dict(trained=p.returncode == 0, installed=bool(rep.get('installed')),
                         loaded=bool(res.get('app_loaded_adapter')), private=H.privacy_violations() == [])
    res['ok'] = all(res['checks'].values())
    return res


SCENARIOS = dict(
    ptt=lambda c, sp: sc_ptt(c, sp),
    ptt_early=lambda c, sp: sc_ptt(c, sp, name='ptt_early', late=-0.1),
    ptt_busy=lambda c, sp: sc_ptt(c, sp, name='ptt_busy', kind='busy'),
    handsfree=sc_handsfree,
    handsfree_learned=lambda c, sp: sc_handsfree(c, sp, 'handsfree_learned', ['--mouth-detector', 'learned']),
    postroll_press=sc_postroll_press,
    hard_limit=sc_hard_limit,
    face_lost=sc_face_lost,
    low_fps=lambda c, sp: sc_ptt(c, sp, name='low_fps', every=2),
    fix=sc_fix,
    context=lambda c, sp: sc_ptt(c, sp, name='context', argv=['--context']),
    no_stream=lambda c, sp: sc_ptt(c, sp, name='no_stream', argv=['--no-stream']),
    accel=sc_accel,
)


def table(rows):
    log(TABLE_HEAD)
    for r in rows:
        if r['scenario'] == 'fit':
            log(f"fit             trained on {r.get('trained_on')} clips from use in {r.get('adapt_minutes')} min, "
                f"installed={r.get('installed')}, app loaded it={r.get('app_loaded_adapter')}  "
                + ('OK' if r['ok'] else 'FAIL ' + str(r['checks'])))
            if r.get('after'):
                rows_after = [r['after']]
                table_row(rows_after[0])
            continue
        table_row(r)


TABLE_HEAD = (f"{'scenario':15s} {'spk':5s} {'sent':>4s} {'takes':>5s} {'typed':>5s} {'WER':>6s} {'rel->txt':>8s} "
              f"{'max':>6s} {'end->txt':>8s} {'decode':>6s} {'lost':>5s}  checks / warnings\n"
              "  (rel->txt: median s from letting go of the key to the text; end->txt: from the last sound; "
              "decode: median s per decoding call; lost: camera frames the app was too busy to take)")


def table_row(r):
    bad = [k for k, v in r['checks'].items() if not v]
    log(f"{r['scenario']:15s} {r['speaker']:5s} {r['sentences']:4d} {r['takes']:5d} {r['typed']:5d} {r['wer']:6.1%} "
        f"{str(r['latency_median']):>8s} {str(r['latency_max']):>6s} {str(r.get('after_speech_median')):>8s} "
        f"{str(r['decode_median']):>6s} {r['frames_lost']:>5d}  {'OK' if not bad else 'FAIL ' + ','.join(bad)}"
        + (f"  | {'; '.join(r['warnings'])}" if r['warnings'] else ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--speakers', default='1001,1005')
    ap.add_argument('--scenarios', default=','.join(ALL))
    ap.add_argument('--single-model', action='store_true', help='one lip-reading model (less memory, faster)')
    ap.add_argument('--accel', action='store_true', help='also run the ONNX encoder engine scenario')
    ap.add_argument('--fit', action='store_true', help='also train from clips kept from use (slow: minutes)')
    ap.add_argument('--fit-speakers', default='1001,1005,1011,1015,1020,1026,1033,1040')
    ap.add_argument('--tmp', default=None, help='where the temporary HOMEs and videos go')
    ap.add_argument('--keep', action='store_true', help='keep the temporary directory')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    ctx = Ctx(a)
    names = [s for s in a.scenarios.split(',') if s] + (['accel'] if a.accel else [])
    log(f"\n[e2e] {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())} {'one model' if a.single_model else 'two models'}, "
        f"speakers {a.speakers}, live camera at real-time pace, key events from their own thread; work dir {ctx.work}")
    log(TABLE_HEAD)
    rows = []
    try:
        for sp in a.speakers.split(','):
            for name in names:
                t = time.monotonic()
                try:
                    r = SCENARIOS[name](ctx, sp)
                except Exception:
                    import traceback
                    r = dict(scenario=name, speaker=sp, sentences=0, takes=0, typed=0, wer=1.0, latency_median=None,
                             latency_max=None, decode_median=None, frames_lost=0, warnings=[], ok=False,
                             checks=dict(harness=False), crash=traceback.format_exc()[-1500:])
                    print(r['crash'], flush=True)
                r['seconds'] = round(time.monotonic() - t, 1)
                rows.append(r); table_row(r)
                with open(JSONL, 'a') as f:
                    f.write(json.dumps(r) + '\n')
        if a.fit:
            r = sc_fit_train(ctx, a.fit_speakers.split(','))
            rows.append(r)
            with open(JSONL, 'a') as f:
                f.write(json.dumps(r) + '\n')
            table([r])
    finally:
        ctx.close()
    log(f"[e2e] {sum(r['ok'] for r in rows)}/{len(rows)} scenarios passed every check; "
        f"privacy: {'real ~/.hush never touched' if not H.privacy_violations() else H.privacy_violations()[:3]}")


if __name__ == '__main__':
    main()
