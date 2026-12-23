"""Does training on SILENT sentences close the gap that eval/sonispeech.py found, and do spoken ones help as well?

Runs on your own computer, on the clips that eval/sonispeech.py cut out (a zip with silent sessions, then --prepare):

  uv run --python 3.12 --with-requirements requirements-hush.txt python eval/sonispeech_train.py

Each arm starts from the original models, trains both with the app's own recipe (hush/adapt.py) and reads 100 silent
sentences from sessions that no training sentence comes from. Default arms: 50 silent sentences, then 50 spoken ones. The
result is printed after every arm. Stop it whenever you like and run the same line again: it goes on where it was (an arm
that was in the middle of training starts that training again).

  --arms silent200,aloud50+silent50     others: silent20, silentall, aloud300 ... "a+b" trains on a first, then on b
  --clean                               delete the trained models and results of this test (not the clips)

Never reads or writes ~/.hush, sends nothing anywhere. SoniSpeech is CC BY-NC 4.0: what is trained on it is for research,
stays in ~/.cache/hush-sonispeech/train and is no part of the app.
"""
import argparse, glob, json, os, re, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.sonispeech import interval

CLIPS = os.path.expanduser('~/.cache/hush-sonispeech')
TEST, DEV, ALOUD = ('silent_eval_013', 'silent_eval_007'), 'silent_train_115', 'voiced_eval_013'
SPREAD = 6     # 50 sentences come from this many sessions in turn, silent and spoken alike


def load(folder):
    """{session: [records that have a clip]}"""
    out = {}
    for f in sorted(glob.glob(f'{folder}/*_*_*.json')):
        out[os.path.basename(f)[:-5]] = [r for r in json.load(open(f)) if r['file']]
    return out


def pool(S, mode, norm):
    """Training sentences of one mode, in a fixed order of which every arm takes the first n: SPREAD sessions in turn, then
    the next SPREAD. Nothing from a test session, and no sentence whose text is tested."""
    tested = {norm(r['text']) for s in (*TEST, DEV, ALOUD) for r in S.get(s, [])}
    names = [s for s in S if s.startswith(f'{mode}_train_') and s != DEV]; out = []
    for i in range(0, len(names), SPREAD):
        group = [[r for r in S[s] if norm(r['text']) not in tested] for s in names[i:i + SPREAD]]
        out += [g[k] for k in range(max(map(len, group))) for g in group if k < len(g)]
    return out


def stages(arm, pools):
    """'aloud50+silent50' -> [records, records]"""
    out = []
    for part in arm.split('+'):
        m = re.fullmatch(r'(silent|aloud)(\d+|all)', part)
        if not m: sys.exit(f'I do not know the arm "{arm}". Examples: silent50, aloud300, silentall, aloud50+silent50')
        p = pools[m[1]]; n = len(p) if m[2] == 'all' else int(m[2])
        if n > len(p) or not n: sys.exit(f'{arm}: only {len(p)} {m[1]} training sentences are cut out. Run eval/sonispeech.py ZIP --prepare first.')
        out.append(p[:n])
    if len(out) > 2: sys.exit(f'{arm}: at most two parts')
    return out


def report(R, arms, info):
    diff = lambda a: 100 * (a[:, 1].sum() - a[:, 0].sum()) / a[:, 2].sum()
    print('\n===== Result (paste from here) =====')
    for name, sessions in (('SILENT, never trained on', TEST), ('ALOUD, never trained on', (ALOUD,))):
        base = {k: r for k, r in R.get('untrained', {}).items() if k[0] in sessions}
        if not base: continue
        print(f'{name}: {len(base)} sentences, {sum(r["words"] for r in base.values())} words, sessions {", ".join(sorted({k[0] for k in base}))}')
        for arm in arms:
            keys = [k for k in base if k in R.get(arm, {})]
            if len(keys) < len(base): continue
            a = np.array([(base[k]['errors'], R[arm][k]['errors'], base[k]['words']) for k in keys]); d = ''
            if arm != 'untrained': lo, hi = interval(a, diff); d = f'  change {diff(a):+.1f} [{lo:+.1f}, {hi:+.1f}]'
            print(f'  {arm:18s} {100 * a[:, 1].sum() / a[:, 2].sum():5.1f}% of words wrong, {100 * np.mean(a[:, 1] == 0):.0f}% perfect{d}'
                  + (f'  (trained {info[arm]["minutes"]:.0f} min on {info[arm]["device"]}, {info[arm]["seconds"] / 60:.0f} min of video)' if arm in info else ''))
    done = [a for a in arms if a != 'untrained' and all(k in R.get(a, {}) for k in R.get('untrained', {}) if k[0] in TEST)]
    if len(done) > 1:
        for b in done[1:]:
            a = np.array([(R[done[0]][k]['errors'], R[b][k]['errors'], r['words']) for k, r in R['untrained'].items() if k[0] in TEST]); lo, hi = interval(a, diff)
            print(f'  silent test, {b} minus {done[0]}: {diff(a):+.1f} [{lo:+.1f}, {hi:+.1f}] (minus: {b} is better)')
    if done:
        ks = [k for k in R['untrained'] if k[0] in TEST]; print('examples (true / untrained / ' + ' / '.join(done) + '):')
        for k in ks[::max(1, len(ks) // 5)][:5]: print('\n'.join(['    ' + R['untrained'][k]['ref'], *(f'      {a}: {R[a][k]["read"]}' for a in ['untrained'] + done)]))
    print('One speaker, one training run an arm: the intervals cover the choice of sentences only.\n===== to here =====', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms', default='silent50,aloud50'); ap.add_argument('--clips', default=CLIPS)
    ap.add_argument('--device', help='cpu, mps or cuda (default: as the app trains)'); ap.add_argument('--clean', action='store_true'); a = ap.parse_args()
    clips = os.path.abspath(os.path.expanduser(a.clips)); home = f'{clips}/train'
    if a.clean: shutil.rmtree(home, ignore_errors=True); print('Deleted', home); return
    S = load(clips); have = [s for s in TEST if s in S]
    if not have: sys.exit(f'No silent test session in {clips}. Run first: python eval/sonispeech.py ~/Downloads/SoniSpeech_05_of_09.zip --prepare')
    if len(have) < len(TEST): print('Not cut out, so left out of the test:', ', '.join(s for s in TEST if s not in S))
    import torch
    from hush.adapt import adapt_models, default_device, normalize_text
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    from hush.trainer import word_errors
    pools = dict(silent=pool(S, 'silent', normalize_text), aloud=pool(S, 'voiced', normalize_text))
    arms = [x.strip() for x in a.arms.split(',')]; plan = {x: stages(x, pools) for x in arms}
    print(f'{len(pools["silent"])} silent and {len(pools["aloud"])} spoken training sentences are cut out', flush=True)
    os.makedirs(home, exist_ok=True); log, device = f'{home}/results.jsonl', a.device or default_device()
    R, info = {}, {}
    if os.path.exists(log):
        for line in open(log):
            try: r = json.loads(line); R.setdefault(r['arm'], {})[r['session'], r['id']] = r
            except ValueError: pass                          # the last line of a run that was stopped
    for f in glob.glob(f'{home}/*.info.json'): info[os.path.basename(f)[:-10]] = json.load(open(f))
    two = SECOND_MODEL if os.path.exists(SECOND_MODEL) else None
    rec = Recognizer(device='cpu', beam=20, lm_weight=0.3, second_model=two, quantize=False)   # full precision for training; 0.3 as in the first runs, to stay comparable
    if two is None: print('One model only: ./setup_hush.sh gets the second')
    test = [r for s in (*have, ALOUD) for r in S.get(s, [])]; array = lambda r: np.load(f'{clips}/{r["file"]}')

    def read(arm):
        todo = [r for r in test if (r['session'], r['id']) not in R.get(arm, {})]; t0 = time.time()
        with open(log, 'a') as f:
            if todo: f.write('\n')
            for i, r in enumerate(todo):
                ref = normalize_text(r['text']); h = rec(array(r), nbest=1); got = normalize_text(h[0]['text']) if h else ''
                r = dict(arm=arm, session=r['session'], id=r['id'], ref=ref, read=got, words=len(ref.split()), errors=word_errors(ref, got))
                f.write(json.dumps(r) + '\n'); f.flush(); R.setdefault(arm, {})[r['session'], r['id']] = r
                s = (time.time() - t0) / (i + 1); print(f'\r  {arm}: {i + 1}/{len(todo)} sentences read, about {s * (len(todo) - i - 1) / 60:.0f} min left ', end='', flush=True)
        if todo: print()

    print('Reading the test sentences with the original models', flush=True); read('untrained')
    for n, arm in enumerate(arms):
        file = f'{home}/{arm}.pt'
        if any((r['session'], r['id']) not in R.get(arm, {}) for r in test):
            if not (os.path.exists(file) and arm in info):
                parts = [[(array(r), r['text']) for r in p] for p in plan[arm]]; t0 = time.time()
                print(f'Arm {n + 1} of {len(arms)}, {arm}: training on {sum(map(len, parts))} sentences, {device}', flush=True)
                fit = dict(epochs=5, first=parts[0] if len(parts) == 2 else None)
                try: sd = adapt_models(rec, parts[-1], device, **fit)
                except RuntimeError as e:
                    if device == 'cpu': raise
                    print(f'{device} training failed ({e}); using the CPU'); rec.unload_adapter(); device, t0 = 'cpu', time.time(); sd = adapt_models(rec, parts[-1], device, **fit)
                info[arm] = dict(minutes=(time.time() - t0) / 60, device=device, seconds=sum(len(c) for p in parts for c, _ in p) / 25)
                torch.save(sd, file + '.tmp'); os.replace(file + '.tmp', file); json.dump(info[arm], open(f'{home}/{arm}.info.json', 'w'))
            if not rec.load_adapter(file): sys.exit(f'{file} cannot be used; delete it and run again')
            read(arm); rec.unload_adapter()
        report(R, ['untrained'] + arms[:n + 1], info)
        if n + 1 < len(arms): print('(more arms follow; stop with Ctrl+C whenever you like)\n', flush=True)


if __name__ == '__main__': main()
