"""What building new sentences does under the beam's own score. usage: r6_lattice_gen_report.py TAG SPLIT..."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.r6_lattice_lib import OUT, Data, errs
tag = sys.argv[1]
for sp in sys.argv[2:]:
    G = pickle.load(open(f'{OUT}/gen_{tag}_{sp}.pkl', 'rb')); D = Data(sp, enc=False)
    cl = [c for c in D.clips if c['i'] in G]; N = sum(len(c['ref'].split()) for c in cl)
    E = lambda f: 100 * sum(f(c, G[c['i']]['pool']) for c in cl) / N
    beam = lambda p: [e for e in p if e['how'] == 'beam']
    ch = [(c, G[c['i']]['pool']) for c in cl if G[c['i']]['pool'][0]['how'] != 'beam']
    d = [errs(p[0]['text'], c['ref']) - errs(beam(p)[0]['text'], c['ref']) for c, p in ch]
    print(f'split {sp} ({len(cl)} clips): beam {E(lambda c, p: errs(c["hyps"][0]["text"], c["ref"])):.2f}  beam list, exact scores {E(lambda c, p: errs(beam(p)[0]["text"], c["ref"])):.2f}  after building {E(lambda c, p: errs(p[0]["text"], c["ref"])):.2f}')
    print(f'   higher-scoring sentence found: {len(ch)} clips (better {sum(x < 0 for x in d)}, worse {sum(x > 0 for x in d)}, same {sum(x == 0 for x in d)}); score gain median {np.median([p[0]["total"] - beam(p)[0]["total"] for _, p in ch]) if ch else 0:.2f}')
    print(f'   best in list (oracle): beam {E(lambda c, p: min(errs(e["text"], c["ref"]) for e in beam(p))):.2f}  with splices {E(lambda c, p: min(errs(e["text"], c["ref"]) for e in p if "look" not in e["how"])):.2f}  with look-alikes too {E(lambda c, p: min(errs(e["text"], c["ref"]) for e in p)):.2f};'
          f'  sentences per clip {np.mean([G[c["i"]]["n0"] for c in cl]):.0f} -> {np.mean([len(G[c["i"]]["pool"]) for c in cl]):.0f}; seconds: list {np.mean([G[c["i"]]["sec"][0] for c in cl]):.2f} + building {np.mean([G[c["i"]]["sec"][1] for c in cl]):.2f}')
