"""The webcam comparison from several machines.
  python eval/r6_objective_webcam.py pack SEED COMMIT OUT.json      # one machine's runs without texts (R6_OUT says where they are)
  python eval/r6_objective_webcam.py unpack a.json b.json           # back into R6_OUT; refuses if a repeated run differs from ours"""
import sys, os, json, glob, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r6_objective_lib as L


def core(r):
    return [x[:2] for x in r['rows']]


if __name__ == '__main__':
    if sys.argv[1] == 'pack':
        import torch
        cpu = next((l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), platform.machine())
        runs = []
        for f in sorted(glob.glob(f'{L.OUT}/cohort/W*_n20_s*.json')):
            r = json.load(open(f)); r['rows'] = core(r); runs.append(r)
        json.dump(dict(seed=int(sys.argv[2]), commit=sys.argv[3], cpu=cpu, torch=torch.__version__, runs=runs), open(sys.argv[4], 'w'))
        print(len(runs), 'runs ->', sys.argv[4])
    else:
        packs = [json.load(open(p)) for p in sys.argv[2:] if p != '--anyway']; new, bad = [], 0
        for d in packs:
            for r in d['runs']:
                p = f"{L.OUT}/cohort/{r['spk']}_{r['var']}_n20_s{r['seed']}.json"
                if os.path.exists(p):
                    o = json.load(open(p)); e = sum(a != b for a, b in zip(core(o), core(r)))
                    print(f"seed {d['seed']} machine ({d['cpu']}): {r['spk']} {r['var']} seed {r['seed']}: {o['wer']} here, {r['wer']} there, {e} of {len(o['rows'])} clips differ"); bad += e
                else: new.append((p, r))
        if bad and '--anyway' not in sys.argv: sys.exit('the machines differ: decide first how to use these runs')
        for p, r in new: json.dump(r, open(p, 'w'))
        print(len(new), 'runs added')
