"""Question 2b: hands-free. hush/segmenter.py (MouthActivity) decides where a take starts and ends.

Continuous video: the 12 takes of each CREMA-D speaker played one after another (15 streams, 180 sentences).
"natural": as recorded, a median 1.2 s between sentences. "paused": every rest lengthened to at least 1.6 s after
the sound ends (bound_lib.cremad_stream), like a user who waits for each sentence to be typed. hush/app.py's step() is replayed on each stream; takes are read
as the app reads them. MEAD takes have no rest around them (see bound_lib), so they are used for one thing only:
how often a wait of h seconds without lip movement ends a take in the middle of a sentence.

A setting is written [paused|natural]:r<start_ratio>_m<start_min>_s<stop_after_s>_p<preroll frames>_t<tail seconds or 'all'>,
today's being r4_m0.01_s0.8_p18_tall.

  python eval/bound_hf.py bounds [settings...]     # boundary errors only, no lip-reading
  python eval/bound_hf.py pauses                   # MEAD: takes ended mid-sentence, by wait
  python eval/bound_hf.py run oracle [settings...] # read the takes (resumable)
  python eval/bound_hf.py report
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L

TODAY = 'paused:r4_m0.01_s0.8_p18_tall'
REST = 1.6


def stream_of(sp, name):
    return L.cremad_stream(sp, REST if name.startswith('paused') or name == 'oracle' else None)


def parse(name):
    d = {p[0]: p[1:] for p in name.split(':')[1].split('_')}
    return dict(start_ratio=float(d['r']), start_min=float(d['m']), stop_after_s=float(d['s']), preroll=int(d['p']),
                tail_s=None if d['t'] == 'all' else float(d['t']))


def segments(stream, name):
    from hush.segmenter import MouthActivity
    c = parse(name)
    act = MouthActivity(start_min=c['start_min'], start_ratio=c['start_ratio'], stop_after_s=c['stop_after_s'],
                        noise_px=0.0)   # the stop rule these experiments were run with (see eval/seg_hf.py for today's)
    return L.handsfree_segments(stream, act, preroll=c['preroll'], tail_s=c['tail_s'])


def speakers():
    return sorted({k[:4] for k, _ in L.cremad_clips()})


def match(stream, segs):
    """Per sentence: the takes that hold at least half of it; per take: the sentences it holds."""
    by_sent, by_seg = [], [[] for _ in segs]
    for j, se in enumerate(stream.sents):
        hit = []
        for i, g in enumerate(segs):
            a, b = stream.ts[g['i0']], stream.ts[g['i1']]
            ov = min(b, se['off']) - max(a, se['on'])
            if ov > 0.5 * (se['off'] - se['on']):
                hit.append(i); by_seg[i].append(j)
        by_sent.append(hit)
    return by_sent, by_seg


def bounds(names):
    for name in names:
        lead, lag, trail, wait, act_end = [], [], [], [], []
        n_sent = missed = merged = spurious = dropped = cut_start = cut_end = 0
        for sp in speakers():
            s = stream_of(sp, name); segs = segments(s, name)
            kept = [g for g in segs if not g['dropped']]; dropped += len(segs) - len(kept)
            by_sent, by_seg = match(s, kept)
            n_sent += len(s.sents); spurious += sum(1 for x in by_seg if not x); merged += sum(1 for x in by_seg if len(x) > 1)
            for se, hit in zip(s.sents, by_sent):
                if not hit:
                    missed += 1; continue
                g = kept[hit[0]]
                if len(by_seg[hit[0]]) == 1 or by_seg[hit[0]][0] == s.sents.index(se):
                    lead.append(se['on'] - s.ts[g['i0']]); lag.append(g['t_start'] - se['on'])
                    cut_start += s.ts[g['i0']] > se['on'] + 0.02
                if len(by_seg[hit[0]]) == 1 or by_seg[hit[0]][-1] == s.sents.index(se):
                    trail.append(s.ts[g['i1']] - se['off']); wait.append(g['t_stop'] - se['off']); act_end.append(g['t_active'] - se['off'])
                    cut_end += s.ts[g['i1']] < se['off'] - 0.02
        q = lambda x: f'median {np.median(x):+.2f} s (5%..95%: {np.percentile(x, 5):+.2f}..{np.percentile(x, 95):+.2f})'
        L.log(f'\n== hands-free boundaries on CREMA-D streams, {name}: {n_sent} sentences')
        L.log(f'   missed {missed}, takes holding 2+ sentences {merged}, takes with no sentence {spurious}, takes dropped as too short {dropped}')
        L.log(f'   start trigger after the audio onset: {q(lag)}')
        L.log(f'   video kept before the audio onset:   {q(lead)};  takes starting after the onset: {cut_start}')
        L.log(f'   last lip movement after the offset:  {q(act_end)}')
        L.log(f'   video kept after the audio offset:   {q(trail)};  takes ending before the offset: {cut_end}')
        L.log(f'   wait from end of speech to reading:  {q(wait)}')


def pauses():
    """MEAD takes (tune and test), each alone from its first frame: does a wait of h s without lip movement end the
    take before the sentence is over (more than 0.3 s of speech left)?"""
    from hush.segmenter import MouthActivity
    al = L.align()
    for part in ('tune', 'test'):
        cl = [c for c in L.mead_clips(part) if os.path.exists(f'{L.TAKES}/{c[0]}.npz')]
        streams = [L.unit(k, r, context=False) for k, r in cl]
        L.log(f'\n== MEAD {part}: takes that a wait of h seconds would end in mid-sentence ({len(cl)} takes, mean {np.mean([s.t_end for s in streams]):.1f} s)')
        for h in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.3):
            n = 0
            for s in streams:
                segs = L.handsfree_segments(s, MouthActivity(stop_after_s=h))
                off = s.sents[0]['off']
                n += any(g['t_active'] < off - 0.3 and g['t_stop'] < s.ts[-1] for g in segs)
            L.log(f'   h={h:.1f} s: {n} of {len(cl)} ({100 * n / len(cl):.0f}%)')


def run(names):
    res = L.Results('hf'); rec = None
    for sp in speakers():
        s = None
        for name in names:
            if res.has(sp, name):
                continue
            s = stream_of(sp, name)
            if rec is None:
                rec = L.make_rec(threads=1)
            if name == 'oracle':   # each sentence with 0.32 s around its audio boundaries
                takes = [dict(idx=s.index(se['on'] - 0.32, se['off'] + 0.32), t0=se['on'] - 0.32, t1=se['off'] + 0.32, wait=0.0) for se in s.sents]
            else:
                takes = [dict(idx=np.arange(g['i0'], g['i1'] + 1), t0=float(s.ts[g['i0']]), t1=float(s.ts[g['i1']]), t_stop=g['t_stop'])
                         for g in segments(s, name) if not g['dropped']]
            out = []
            for tk in takes:
                r = L.read_take(rec, s, tk['idx']); r.update(t0=round(tk['t0'], 3), t1=round(tk['t1'], 3), t_stop=round(tk.get('t_stop', tk['t1']), 3))
                out.append(r)
            refs = [se['ref'] for se in s.sents]
            err = L.sentence_errors(refs, [r['hyp'] for r in out])
            res.put(sp, name, takes=out, err=err, nw=[len(r.split()) for r in refs])
            print(sp, name, sum(err), sum(len(r.split()) for r in refs), ' / '.join(r['hyp'] for r in out)[:150], flush=True)


def rows(res, name, sps):
    out = []
    for sp in sps:
        r = res.get(sp, name)
        out += [dict(err=e, nw=n) for e, n in zip(r['err'], r['nw'])]
    return out


def report():
    res = L.Results('hf'); sp_all = speakers()
    names = [TODAY] + sorted({c for _, c in res.d} - {TODAY, 'oracle'})
    for label, sps in (('tune half (speakers 1, 3, ..)', sp_all[0::2]), ('test half', sp_all[1::2]), ('all 15 speakers', sp_all)):
        if not all(res.has(x, 'oracle') and res.has(x, TODAY) for x in sps):
            continue
        o = rows(res, 'oracle', sps)
        tk = [t for x in sps for t in res.get(x, 'oracle')['takes']]
        L.log(f'\n== hands-free on CREMA-D streams with lengthened pauses, {label}: {len(o)} sentences')
        L.log(f'   each sentence cut 0.32 s outside its sound (oracle): {L.wer(o):.1f}% of words wrong; {sum(t["T"] for t in tk)} frames read in {sum(t["sec"] for t in tk):.0f} s')
        for name in names:
            if not all(res.has(x, name) for x in sps):
                continue
            b = rows(res, name, sps); tk = [t for x in sps for t in res.get(x, name)['takes']]
            ref, what = (o, 'against oracle') if name == TODAY else (rows(res, TODAY, sps), 'against today ')
            L.log(f'   {name.split(":")[1]:24s} {what} {L.fmt_paired(ref, b)}   {len(tk)} takes, {sum(t["T"] for t in tk)} frames read in {sum(t["sec"] for t in tk):.0f} s')


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'bounds': bounds(args or [TODAY])
    elif cmd == 'pauses': pauses()
    elif cmd == 'run': run(args or ['oracle', TODAY])
    else: report()
