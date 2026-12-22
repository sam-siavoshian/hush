"""A long pause inside one take: is the still video read as words?

A take longer than 6 s is read in pieces cut at pauses (hush/quality.py). This compares two ways of cutting:
  old   quality.split_points: one cut in the middle of each still stretch, every piece read
  new   quality.read_spans: still stretches around a blip are one pause, only 0.32 s of a pause is kept on each side,
        and a piece in which the lips hardly move is not read (what hush/app.py does now)
on takes that hold two sentences: for each CREMA-D speaker the pairs (1st, 2nd), (3rd, 4th), ... of their 12 takes, as
one push-to-talk take from 0.6 s before the first sound of the first to 0.28 s after the last sound of the second
(pressed 0.3 s early, the 9-frame pre-roll, the post-roll). 90 takes, 15 speakers, for each rest between the two:
  3.0, 5.0  at least that many seconds of rest after the first sentence (bound_lib.cremad_stream plays the take's
            last rest frames back and forth: real frames, real landmark jitter)
As recorded (a median 1.2 s between the sentences' sounds) no pair is over 6 s, so nothing is cut either way.
The parameters of read_spans (0.32 s kept, 0.4 s of movement needed) were set before any take was read; nothing
was tuned, the two halves of the speakers are reported for comparison with the other boundary experiments. (The
merging of still stretches around a blip was added after a first reading of the 3 s takes, for a unit test; it
changed no word there. The 5 s takes were read with the final version only.)

  python eval/seg_pause.py run        # reads the takes (resumable; flock /home/user/data/locks/heavy.lock)
  python eval/seg_pause.py report
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L
from eval.bound_hf import speakers

RESTS = (3.0, 5.0)
HOW = ('old', 'spans')
LOG = os.path.join(L.EVAL, 'seg_results.log')


def log(s):
    print(s, flush=True)
    with open(LOG, 'a') as f:
        f.write(s + '\n')


def name(rest):
    return 'natural' if rest is None else f'{rest:g}'


def takes(sp, rest):
    """[(pair index, stream, camera frame indices, (sentence a, sentence b))]"""
    s = L.cremad_stream(sp, rest)
    return [(j, s, s.index(s.sents[j]['on'] - 0.6, s.sents[j + 1]['off'] + 0.28), (s.sents[j], s.sents[j + 1]))
            for j in range(0, len(s.sents) - 1, 2)]


def spans_of(lms, how):
    from hush import quality
    if how == 'spans':
        return quality.read_spans(lms)
    cuts = quality.split_points(lms)
    return [(a, b) for a, b in zip([0] + cuts, cuts + [len(lms)])]


def run():
    from hush import quality
    from hush.roi import mouth_crops, resample_to_25fps
    res = L.Results('pause'); rec = None
    for rest in RESTS:
        for sp in speakers():
            if all(res.has(f'{sp}_{j}', f'{name(rest)}:{how}') for j in range(0, 12, 2) for how in HOW):
                continue
            for j, s, idx, (sa, sb) in takes(sp, rest):
                sel = resample_to_25fps(s.ts[idx])
                lms = [s.lms[idx[i]] for i in sel]
                crops = mouth_crops([s.frames[idx[i]] for i in sel], lms)
                t0 = float(s.ts[idx[0]])
                rest_span = ((sa['off'] - t0) * 25, (sb['on'] - t0) * 25)   # between the two sentences' sounds
                cache = {}
                for how in HOW:
                    if res.has(f'{sp}_{j}', f'{name(rest)}:{how}'):
                        continue
                    if rec is None:
                        rec = L.make_rec(threads=3)
                    pieces = []
                    for a, b in spans_of(lms, how):
                        if b - a < 10:
                            continue
                        if (a, b) not in cache:
                            t = time.time(); nb = rec(crops[a:b], nbest=1)
                            cache[(a, b)] = (nb[0]['text'] if nb else '', quality.confidence(nb[0]) if nb else -9.0, time.time() - t)
                        text, conf, sec = cache[(a, b)]
                        pieces.append(dict(a=a, b=b, text=text, conf=round(conf, 4), sec=round(sec, 3),
                                           in_rest=bool(a >= rest_span[0] and b <= rest_span[1])))
                    read = [p for p in pieces if p['text']]
                    refs = [sa['ref'], sb['ref']]
                    err = L.sentence_errors(refs, [p['text'] for p in read])
                    r = res.put(f'{sp}_{j}', f'{name(rest)}:{how}', pieces=pieces, T=len(crops), err=sum(err),
                                nw=sum(len(x.split()) for x in refs), conf=min([p['conf'] for p in read], default=-9.0))
                    print(sp, j, name(rest), how, r['err'], r['nw'], f"{r['conf']:.2f}", ' | '.join(p['text'] for p in pieces), flush=True)


def report():
    from hush import quality
    res = L.Results('pause'); sps = speakers()
    for rest in RESTS:
        for label, half in (('tune half', sps[0::2]), ('test half', sps[1::2]), ('all 15 speakers', sps)):
            keys = [f'{sp}_{j}' for sp in half for j in range(0, 12, 2)]
            if not all(res.has(k, f'{name(rest)}:{h}') for k in keys for h in HOW):
                continue
            o = [res.get(k, f'{name(rest)}:old') for k in keys]; n = [res.get(k, f'{name(rest)}:spans') for k in keys]
            log(f'\n== two sentences in one take, rest {name(rest)}, {label}: {len(keys)} takes, mean {np.mean([r["T"] for r in o]) / 25:.1f} s, '
                f'{sum(r["T"] > 150 for r in o)} over 6 s')
            for tag, rows in (('old', o), ('new', n)):
                fr = sum(p['b'] - p['a'] for r in rows for p in r['pieces']); sec = sum(p['sec'] for r in rows for p in r['pieces'])
                log(f'   {tag}: {L.wer(rows):5.1f}% of words wrong; takes held back as "Not sure" {sum(r["conf"] < quality.LOW_CONF for r in rows)}; '
                    f'pieces read that lie wholly in the rest {sum(p["in_rest"] and bool(p["text"]) for r in rows for p in r["pieces"])}; '
                    f'{fr} frames read in {sec:.0f} s ({sec / len(rows):.2f} s a take)')
            log(f'   new against old: {L.fmt_paired(o, n)}')


if __name__ == '__main__':
    run() if sys.argv[1:2] == ['run'] else report()
