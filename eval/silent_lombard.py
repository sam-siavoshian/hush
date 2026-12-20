"""Lombard Grid (real hyper-articulated vs plain speech, same speakers): do the label-free motion statistics see the
difference in articulation that the tracked landmarks show?  python eval/silent_lombard.py"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, silent_lib as L, silent_raw as R
rows = []
for cond in ('plain', 'lombard'):
    z = np.load(f'{L.DATA}/lombard_{cond}.npz', allow_pickle=True)
    for i in range(len(z['labels'])):
        v, p = z[f'v{i}'], z[f'lm{i}']; meta = json.loads(str(z['meta'][i]))
        la, lo = R.lip_stats(p); fa, fr = L.motion_stats(v)
        rows.append(dict(cond=cond, spk=meta['spk'], T=len(v), lm_amp=la, lm_open=lo, flow_amp=fa, flow_rate=fr))
json.dump(rows, open(f'{L.DATA}/lombard_stats.json', 'w'))
spk = sorted({r['spk'] for r in rows})
print(f'{"spk":<5}' + ''.join(f'{k:>22}' for k in ('lm_amp', 'lm_open', 'flow_amp', 'flow_rate', 'T')) + '   (plain -> lombard)')
ratios = {k: [] for k in ('lm_amp', 'lm_open', 'flow_amp', 'flow_rate', 'T')}
for s in spk:
    line = f'{s:<5}'
    for k in ratios:
        a = np.mean([r[k] for r in rows if r['spk'] == s and r['cond'] == 'plain']); b = np.mean([r[k] for r in rows if r['spk'] == s and r['cond'] == 'lombard'])
        ratios[k].append(b / a); line += f'{a:9.2f} -> {b:7.2f} '
    print(line)
print('lombard/plain ratio, mean over speakers (and how many speakers > 1):')
for k, v in ratios.items():
    print(f'  {k:<10} {np.mean(v):.3f}  ({sum(x > 1 for x in v)}/{len(v)})')
r = np.corrcoef(np.log(ratios['lm_amp']), np.log(ratios['flow_amp']))[0, 1]
print(f'across speakers, corr(log landmark-amp ratio, log flow-amp ratio) = {r:.2f}')
la = np.array([r['lm_amp'] for r in rows]); fa = np.array([r['flow_amp'] for r in rows])
print(f'across all {len(rows)} clips, corr(landmark amp, flow amp) = {np.corrcoef(la, fa)[0, 1]:.2f}')
