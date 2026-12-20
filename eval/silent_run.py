"""Run transform conditions over a clip set and cache every hypothesis (resumable).

  python eval/silent_run.py --set lrs3_A --conds "none|none;flow:0.6|none;flow:0.6|eul:1.5" --mode ctc
A condition is "simulation chain|correction chain" (see silent_lib). Rows go to /home/user/data/silent/hyp_<set>.jsonl,
one per (condition, mode, clip). --mode ctc is greedy CTC (0.6 s per clip, for tuning); beam is beam 10 + LM.
  python eval/silent_run.py --set lrs3_A --report [--base "none|none"]     prints corpus WER and paired differences
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import silent_lib as L


def load_set(name, n=None):
    if name.startswith('lrs3_'):
        return L.load_split(name[5:], n)
    z = np.load(f'{L.DATA}/{name}.npz', allow_pickle=True)          # any other set built by a silent_* script
    labels = [str(x) for x in z['labels']]
    return [(z[f'v{i}'], labels[i]) for i in range(n or len(labels))]


def hyp_path(name):
    return f'{L.DATA}/hyp_{name}.jsonl'


def load_rows(name):
    rows = {}
    if os.path.exists(hyp_path(name)):
        for line in open(hyp_path(name)):
            try: r = json.loads(line)
            except ValueError: continue
            rows[(r['cond'], r['mode'], r['i'])] = r
    return rows


def run(name, conds, mode, n=None, threads=1, beam=10):
    clips = load_set(name, n)
    done = load_rows(name)
    todo = [c for c in conds if any((c, mode, i) not in done for i in range(len(clips)))]
    if not todo:
        return
    rd = L.Reader(beam=beam, threads=threads, light=mode == 'ctc')
    out = open(hyp_path(name), 'a')
    sim_cache = {}
    for c in todo:
        sim, _, corr = c.partition('|')
        t0 = time.time()
        for i, (v, ref) in enumerate(clips):
            if (c, mode, i) in done: continue
            key = (sim, i)
            if key not in sim_cache:
                if len(sim_cache) > 400: sim_cache.clear()
                sim_cache[key] = L.apply_pixel(v, sim)
            x, inside = L.apply_pixel(sim_cache[key][0], corr)
            inside = sim_cache[key][1] + inside
            row = dict(cond=c, mode=mode, i=i)
            for k, a in [o for o in inside if o[0] == 'nrate']:
                # two-pass rate normalisation: first-pass token rate -> resample to the voiced reference rate
                inside = [o for o in inside if o[0] != 'nrate']
                tr = rd.token_rate(x, inside)
                r = float(np.clip((L.ref_stats()['tok_rate'] / max(tr, 0.5)) ** (a or 1.0), 0.6, 1.7))
                row['tr'], row['r'] = round(tr, 3), round(r, 3)
                x = L.change_rate(x, r)
            e = rd.encode(x, inside)
            row['T'] = len(x)
            if mode == 'ctc':
                row['hyp'], row['conf'], row['ent'], row['ntok'], row['conf_nb'] = rd.ctc(e, full=True)
            else:
                row['hyp'], row['conf'] = rd.beam(e)
            row['err'], row['nw'] = L.word_errs(ref, row['hyp'])
            out.write(json.dumps(row) + '\n'); out.flush()
            done[(c, mode, i)] = row
        rs = [done[(c, mode, i)] for i in range(len(clips))]
        print(f'{name} {mode} {c:<40} WER {L.corpus_wer([r["err"] for r in rs], [r["nw"] for r in rs]):.1%} '
              f'conf {np.mean([r["conf"] for r in rs]):.3f}  ({time.time() - t0:.0f}s)', flush=True)


def report(name, mode, base=None, n=None, like=None):
    rows = load_rows(name)
    conds = sorted({k[0] for k in rows if k[1] == mode})
    if like: conds = [c for c in conds if like in c or c == base]
    table = {}
    for c in conds:
        rs = [rows.get((c, mode, i)) for i in range(n or 10 ** 6) if (c, mode, i) in rows]
        table[c] = rs
    N = max(len(v) for v in table.values())
    for c, rs in table.items():
        if len(rs) < N: continue
        e = [r['err'] for r in rs]; w = [r['nw'] for r in rs]
        line = f'{name} {mode} {c:<44} WER {L.corpus_wer(e, w):6.1%} conf {np.mean([r["conf"] for r in rs]):7.3f}'
        b = base if base is not None else None
        if b and b in table and len(table[b]) == N and b != c:
            p = L.paired([r['err'] for r in table[b]], e, w)
            line += f'  vs base {p["diff"]:+.1f} [{p["lo"]:+.1f},{p["hi"]:+.1f}] better {p["better"]} worse {p["worse"]}'
        print(line)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='lrs3_A'); ap.add_argument('--conds', default='none|none')
    ap.add_argument('--mode', default='ctc'); ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--threads', type=int, default=1); ap.add_argument('--beam', type=int, default=10)
    ap.add_argument('--report', action='store_true'); ap.add_argument('--base', default=None); ap.add_argument('--like', default=None)
    a = ap.parse_args()
    if a.report:
        report(a.set, a.mode, a.base, a.n, a.like)
    else:
        run(a.set, [c if '|' in c else c + '|none' for c in a.conds.split(';')], a.mode, a.n, a.threads, a.beam)
