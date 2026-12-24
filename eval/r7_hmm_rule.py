"""Round 7, T2b for the Gaussian HMM: trained on sentences with the planted rule (command decides preposition), read on the TUNING people. Settings: the best of eval/r7_hmm_run.py.

  python eval/r7_hmm_rule.py run --jobs 4 [--kind pixels]      # 16 trainings, resumable, $R7_OPP/hmm_b_<kind>; the files look like those of eval/r7_opponents_rule.py"""
from r7_hmm_person import *
import r7_opponents_rule as B


def one(j):
    torch.set_num_threads(1); b, turn, q, out = j['best'], j['turn'], j['q'], j['out']; c, M = b['c'], b['M']
    with claim(out) as mine:
        if not mine: return
        rec = B.chosen('main', turn, q); h = H.Hmm(c['units'], c['states']); t = time.time(); tr = [(x, r['text']) for x, r in feats(rec, c, j['kind']) if len(x) >= len(h.path(r['text'])) - 2]
        h.fit(tr, [m for m in MIX if m <= M]); torch.save(dict(c=c, w=h.w, mu=h.mu, var=h.var, stay=h.stay), out[:-5] + '.pt'); te = feats(recordings('tune'), c, j['kind'])
        read(h, b, turn, q, rec, te, out, dict(train_s=round(time.time() - t), clips_used=len(tr)))


def read(h, b, turn, q, rec, te, out, extra):
    recs = [r for _, r in te]; s = flat(torch.stack([h.scores(h.emit(x.double())) for x, _ in te]) * b['scale']); p = B.rule_table('main', turn, q, rec)
    json.dump(dict(extra, config=b['c'], rule='main', turn=turn, q=q, ids=[r['id'] for r in recs], broken=[int(not B.R.holds4(r['code'], turn)) for r in recs], read={'+0.00': judge(s, recs), '+1.00': judge(flat(s + p), recs)}), open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)


def main(a):
    if a.what == 'one': return one(json.loads(a.job))
    out = f'{OUT}/hmm_b_{a.kind}'; os.makedirs(out, exist_ok=True); name_ = lambda t, q: f'{out}/t{t}_q{q}.json'
    if a.what == 'run':
        b = best_of(a.kind, f'{OUT}/hmm'); js = [dict(best=b, kind=a.kind, turn=t, q=q, out=name_(t, q)) for t in B.TURNS for q in B.SHARES if not os.path.exists(name_(t, q))]; run = []
        while js or run:
            while js and len(run) < a.jobs: run.append(subprocess.Popen([sys.executable, __file__, 'one', '--job', json.dumps(js.pop(0))], env=dict(os.environ, OMP_NUM_THREADS='1')))
            run = alive(run); time.sleep(1)
    for q in B.SHARES[1:]:
        x, c = B.rate([name_(t, q) for t in B.TURNS]), B.rate([name_(t, 'none') for t in B.TURNS]); print(f'tuning people, rule in {q} of the training sentences, broken in the test: preposition wrong {x:.1f}%, control {c:.1f}%')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['run', 'one', 'report']); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--kind', default='net', choices=['net', 'pixels']); ap.add_argument('--job'); main(ap.parse_args())
