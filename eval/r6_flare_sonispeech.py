"""Does FLARE voting along help with REAL silent mouthing? One run, on your own computer, one block to paste.

  uv run --python 3.12 --with-requirements requirements-hush.txt python eval/r6_flare_sonispeech.py

It uses the clips eval/sonispeech.py cut out and, if you have run eval/sonispeech_train.py, the Hush models that trained on
silent sentences there (arm silent50 by default): they are reused, not trained again, and only FLARE learns the same sentences.
Without them it compares the models as shipped only, and says so.

First run: downloads about 1.7 GB from the authors' page (huggingface.co/Anony94/FLARE-checkpoints), keeps 0.8 GB, needs 2.6 GB
of free disk for a moment. Expected times are printed as it goes; they were measured on a 4-core cloud machine, not on a Mac
(50 sentences: about 12 minutes of training). The whole run used 9 GB of memory at most; with too little free, FLARE's training
is skipped and the output says so. Stop it whenever you like and run the same line again: it goes on where it was (a training in
the middle starts again). It never reads or writes ~/.hush and sends nothing anywhere.

  --arm silent200     another arm of eval/sonispeech_train.py
  --clean             delete FLARE's weights and these results (not the clips, not sonispeech_train's results)

Nothing is chosen here: FLARE Large, lips only, beside Hush's main model; 10 sentences from each side, each scored by both, equal
weight. FLARE's authors label the weights MIT; part of its training video was for research only (docs/research/r6_flare.md),
and SoniSpeech is CC BY-NC 4.0, so this is a research test.
"""
import argparse, json, os, resource, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.sonispeech_train import ALOUD, CLIPS, TEST, load, pool, stages

TRAIN, READ = 0.23, 9.0      # minutes per clip (5 passes) and seconds per sentence (all rows), on 4 cloud cores
# (pass, row, label): a pass is one state of the models
ROWS = [('shipped', 'hush', 'Hush as shipped'), ('shipped', 'vote', 'Hush + FLARE as shipped'), ('trained', 'hush', 'Hush trained'),
        ('trained', 'vote', 'Hush trained + FLARE as shipped'), ('both', 'vote', 'Hush trained + FLARE trained'), ('both', 'flare', 'FLARE alone, trained')]


def main_only(rec, voter):
    """The same recognizer without its second model, and knowing that FLARE votes, as in the app."""
    import copy
    r = copy.copy(rec); r.model2, r.voting, r._fast, r.flare = None, False, None, voter; r.set_vocabulary([])
    return r


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)


def table(R, test, rows, words):
    """R: {(pass, session, id): {row: errors}}; test: [(session, id)]; words: {(session, id): words}."""
    from eval.r6_flare_lib import boot
    out, n = [], [words[k] for k in test]
    e = {(p, r): [R[p, *k][r] for k in test] for p, r, _ in rows}
    for p, r, label in rows:
        line = f'  {label:32s} {100 * sum(e[p, r]) / sum(n):5.1f}% of words wrong'
        for against, name in ((('shipped', 'hush'), 'Hush as shipped'), (('trained', 'hush'), 'Hush trained')):
            if against in e and (p, r) != against and (against[0] == 'shipped') == (p == 'shipped'): line += '  against %s %+.1f [%+.1f, %+.1f]' % (name, *boot(e[against], e[p, r], n))
        out.append(line)
    for s in sorted({k[0] for k in test}):
        i = [j for j, k in enumerate(test) if k[0] == s]
        out.append(f'    {s} ({len(i)} sentences): ' + ', '.join(f'{label} {100 * sum(e[p, r][j] for j in i) / sum(n[j] for j in i):.1f}' for p, r, label in rows))
    return out


def learn(home, path, clips, pairs, arm):
    """FLARE's part, trained on the sentences Hush's arm was trained on. Hush is not in memory now."""
    import torch
    from hush.flare_vote import FlareVoter, give_back
    print(f'FLARE learns the {len(pairs)} sentences of arm {arm}: about {TRAIN * len(pairs):.0f} minutes on the machine this was timed on', flush=True)
    t = time.time(); v = FlareVoter(path)
    try: part = v.learn([(np.load(f'{clips}/{r["file"]}'), r['text']) for r in pairs])
    except MemoryError as e: print(f'Skipped: {e}. The rows with a trained FLARE are left out.', flush=True); return None
    torch.save(dict(part=part, minutes=(time.time() - t) / 60), f'{home}/{arm}.pt.tmp'); os.replace(f'{home}/{arm}.pt.tmp', f'{home}/{arm}.pt'); del v; give_back()
    return part


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='silent50'); ap.add_argument('--clips', default=CLIPS); ap.add_argument('--clean', action='store_true'); a = ap.parse_args()
    clips = os.path.abspath(os.path.expanduser(a.clips)); home, theirs = clips + '/flare', f'{clips}/train/{a.arm}.pt'
    if a.clean: shutil.rmtree(home, ignore_errors=True); print('Deleted', home); return
    S = load(clips); test = [r for s in (*TEST, ALOUD) for r in S.get(s, [])]
    if not any(r['session'] in TEST for r in test): sys.exit(f'No silent test session in {clips}. Run first: python eval/sonispeech.py ~/Downloads/SoniSpeech_05_of_09.zip --prepare')
    import torch
    from hush.adapt import normalize_text
    from hush.flare_get import get
    from hush.flare_vote import FlareVoter, as_hush_writes, give_back
    from hush.trainer import word_errors
    trained = os.path.exists(theirs)
    if trained: print(f'Reusing the Hush models of arm {a.arm} from eval/sonispeech_train.py. Its table is not reused: it reads in full precision and with language-model weight 0.3, this script the way the app does, so Hush reads again here and its rows can differ a little')
    else: print(f'NOT INCLUDED: trained models. There is no arm {a.arm} in {clips}/train; run eval/sonispeech_train.py first, then this line again. Models as shipped only.')
    sys.stdout.flush(); os.makedirs(home, exist_ok=True); path = get('large', home); part = None
    if trained:
        if os.path.exists(f'{home}/{a.arm}.pt'): part = torch.load(f'{home}/{a.arm}.pt', weights_only=True)['part']
        else:
            pools = {m: pool(S, w, normalize_text) for m, w in (('silent', 'silent'), ('aloud', 'voiced'))}; parts = stages(a.arm, pools)
            if len(parts) > 1: sys.exit('Only arms with one part, such as silent50')
            part = learn(home, path, clips, parts[0], a.arm)
    from eval.sonispeech import recognizer
    rec = recognizer(); rec.auto_lm = True; rec.set_vocabulary([])      # the app's rule for the language model's weight, not sonispeech_train's 0.3
    voter = FlareVoter(path, quantize=rec.quantize); lm = [x.beam_search.weights['lm'] for x in (rec, main_only(rec, voter))]     # what the two searches really use
    log = f'{home}/reads.jsonl'; R, W, T = {}, {(r['session'], r['id']): len(normalize_text(r['text']).split()) for r in test}, {}
    stamp = [a.arm, *lm, rec.quantize]                     # reads made with other settings are not mixed in
    if os.path.exists(log):
        for l in open(log):
            try: r = json.loads(l)
            except ValueError: continue                   # the last line of a run that was stopped
            if r['stamp'] == stamp: R[r['pass'], r['session'], r['id']] = r['errors']; T[r['pass'], r['session'], r['id']] = r['read']
    passes = ['shipped'] + ['trained'] * trained + ['both'] * (part is not None)
    left = sum((p, r['session'], r['id']) not in R for p in passes for r in test)
    if left: print(f'{left} readings to do: about {READ / 3 * left / 60:.0f} minutes on the machine this was timed on', flush=True)
    for p in passes:
        todo = [r for r in test if (p, r['session'], r['id']) not in R]
        if not todo: continue
        if p != 'shipped' and not rec.load_adapter(theirs): sys.exit(f'{theirs} cannot be used')
        voter.personal(part if p == 'both' else {}); one = main_only(rec, voter); t = time.time()
        with open(log, 'a') as f:
            f.write('\n')
            for i, r in enumerate(todo):
                x = np.load(f'{clips}/{r["file"]}'); text = lambda l: normalize_text(l[0]['text']) if l else ''; both = p != 'both'
                heard, enc = voter.beside(x, None, lambda: rec.encode(x) if both else one.encode(x)); first = enc[0] if isinstance(enc, tuple) else enc
                read = dict(vote=text(voter(one, first, one.decode(first, 10), heard)), flare=normalize_text(as_hush_writes(heard[1][0][0])) if heard[1] else '')
                if both: read['hush'] = text(rec.decode(enc, 10))
                err = {k: word_errors(normalize_text(r['text']), v) for k, v in read.items()}; key = (p, r['session'], r['id']); R[key], T[key] = err, read
                f.write(json.dumps({'pass': p, 'session': r['session'], 'id': r['id'], 'stamp': stamp, 'errors': err, 'read': read}) + '\n'); f.flush()
                s = (time.time() - t) / (i + 1); print(f'\r  {p}: {i + 1}/{len(todo)} sentences, about {s * (len(todo) - i - 1) / 60:.0f} min left ', end='', flush=True)
        print()
    rows = [x for x in ROWS if x[0] in passes]; print(f'\n===== Result (paste from here) =====\nlanguage-model weight {lm[0]} for Hush alone, {lm[1]} with FLARE, {8 if rec.quantize else 32}-bit, most memory used {peak():.1f} GB' + (f', Hush and FLARE trained on arm {a.arm}' if part is not None else ''))
    for name, ses in (('SILENT, never trained on', TEST), ('ALOUD, never trained on', (ALOUD,))):
        ks = [(r['session'], r['id']) for r in test if r['session'] in ses]
        if ks: print(f'{name}: {len(ks)} sentences, {sum(W[k] for k in ks)} words'); print('\n'.join(table(R, ks, rows, W)))
    last = [x for x in rows if x[1] == 'vote'][-1]; base = 'trained' if trained else 'shipped'; ref = {(r['session'], r['id']): normalize_text(r['text']) for r in test}
    ks = [k for k in ref if k[0] in TEST and T[last[0], *k]['vote'] != T[base, *k]['hush']]; print(f'silent examples (true / Hush {base} / {last[2]}):')
    for k in ks[::max(1, len(ks) // 6)][:6]: print(f'    {ref[k]}\n      h: {T[base, *k]["hush"]}\n      v: {T[last[0], *k]["vote"]}')
    print('One speaker, one training run: the intervals cover the choice of sentences only.\n===== to here =====')


if __name__ == '__main__': main()
