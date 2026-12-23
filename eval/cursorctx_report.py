"""Tables for docs/research/cursor_context.md from the cached scores of eval/cursorctx_score.py. Appends to
eval/cursorctx_results.log.  --picks: also write the first guess each arm ends with (for --pass2 of the build)."""
import sys, os, json, hashlib, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.cursorctx_lib import OUT, load, edits
from eval.wc_lib import boot_diff
from hush.llm import NBestRescorer
ap = argparse.ArgumentParser(); ap.add_argument('--picks', action='store_true'); ap.add_argument('--splits', default='B,C,B+C,A')
ap.add_argument('--examples', type=int, default=8); ap.add_argument('--log', default='eval/cursorctx_results.log'); a = ap.parse_args()
W_CTX, W_PLAIN, TOP = 0.7, -0.5, NBestRescorer.TOP     # the app's weights (hush/llm.py); nothing is tuned here
ctxs = json.load(open(f'{OUT}/contexts.json'))
if os.path.exists(f'{OUT}/contexts_pass2.json'):
    for i, c in json.load(open(f'{OUT}/contexts_pass2.json')).items(): ctxs[i].update(c)
cache = json.load(open(f'{OUT}/llm.json'))
key = lambda i, c: f'{i}|' + hashlib.sha1(NBestRescorer.last_words(c).encode()).hexdigest()[:16]
def out(*x):
    s = ' '.join(str(v) for v in x); print(s, flush=True)
    with open(a.log, 'a') as f: f.write(s + '\n')

def pick(c, arm):
    """Index of the guess the app would type: NBestRescorer.rerank with this arm's context (none: the first guess)."""
    ctx = ctxs[str(c.i)].get(arm, '')
    if arm == 'a' or not ctx or len(c.texts) < 2: return 0
    k = key(c.i, ctx)
    if k not in cache: return None
    f = [c.scores[j] + W_CTX * cache[k][j] + W_PLAIN * cache[f'plain|{c.i}'][j] for j in range(min(TOP, len(c.texts)))]
    return max(range(len(f)), key=lambda j: (f[j], -j))

ARMS = ['a', 'b', 'bh', 'c0', 'c1', 'c2', 'd0', 'd1', 'd2', 'c+', 'x', 'n25', 'rT', 'rS']
NAMES = {'a': '(a) no context', 'b': '(b) true text, as the transcript has it', 'bh': '(b2) true words, typed as Hush types them',
         'c': '(c) own output, simulated', 'd': '(d) own output, flagged words fixed', 'c+': '(c+) own output after its own re-ranking',
         'x': 'text of another talk (stale history)', 'n25': 'true text, 25% random wrong words (README arm)',
         'rT': 'earlier test clips of the talk, true', 'rS': 'earlier test clips of the talk, as Hush read them'}
picks = {}
for split in a.splits.split(','):
    clips = [c for s in split.split('+') for c in load(s)]
    den = np.array([len(c.ref) for c in clips], float)
    E = {}
    for arm in ARMS:
        if arm != 'a' and not any(ctxs[str(c.i)].get(arm) for c in clips): continue
        p = [pick(c, arm) for c in clips]
        if any(v is None for v in p): continue
        E[arm] = np.array([edits(c.texts[j], c.ref) for c, j in zip(clips, p)], float)
        for c, j in zip(clips, p): picks.setdefault(str(c.i), {})[arm] = ' '.join(c.texts[j])
    for g in 'cd':     # the mean of the random draws that were scored
        have = [E[f'{g}{k}'] for k in range(3) if f'{g}{k}' in E]
        if have: E[g] = np.mean(have, 0); E[g + '#'] = len(have)
    nctx = sum(bool(ctxs[str(c.i)].get('b')) for c in clips); nsn = sum(bool(ctxs[str(c.i)].get('rT')) for c in clips)
    out(f'\n=== split {split}: {len(clips)} clips, {int(den.sum())} words; {nctx} with transcript context, {nsn} with earlier test clips of the talk ==='
        + ('   [tuning split of earlier work; nothing was tuned here]' if split == 'A' else '') + ('   [C: used as a test by several earlier studies]' if 'C' in split else ''))
    out(f'oracle of the top {TOP}: {100 * sum(min(edits(t, c.ref) for t in c.texts[:TOP]) for c in clips) / den.sum():.2f}%')
    out(f'{"arm":52s} {"WER":>7s} {"change":>7s}  {"95% CI":>16s}  better/worse')
    def row(name, e, base):
        lo, hi = boot_diff(e, base, den); d = e - base
        return f'{name:52s} {100 * e.sum() / den.sum():6.2f}% {100 * d.sum() / den.sum():+7.2f}  [{lo:+.2f}, {hi:+.2f}]  {int((d < 0).sum())} / {int((d > 0).sum())}'
    out(f'{NAMES["a"]:52s} {100 * E["a"].sum() / den.sum():6.2f}%')
    for arm in ['b', 'bh', 'c', 'd', 'c+', 'x', 'n25', 'rT', 'rS']:
        if arm in E: out(row(NAMES[arm] + (f' (mean of {E[arm + "#"]} draws)' if arm + '#' in E and E[arm + '#'] > 1 else ''), E[arm], E['a']))
    for k in range(3):
        if f'c{k}' in E and E.get('c#', 1) > 1: out(row(f'    draw {k}: (c)', E[f'c{k}'], E['a'])); out(row(f'    draw {k}: (d)', E[f'd{k}'], E['a']))
    out('-- one arm against another (change = first minus second; negative: the first is better) --')
    for x, y in [('b', 'c'), ('bh', 'c'), ('b', 'bh'), ('d', 'c'), ('b', 'd'), ('bh', 'd'), ('c+', 'c0'), ('b', 'c+'), ('x', 'c'), ('rT', 'rS')]:
        if x in E and y in E: out(row(f'{x} vs {y}', E[x], E[y]).replace(f'{100 * E[x].sum() / den.sum():6.2f}%', '       '))
    if split == 'B' and a.examples and 'c0' in E:
        out('\n-- examples (split B, draw 0): a wrong own-output context picks a worse guess than the true text does --')
        bad = sorted(range(len(clips)), key=lambda k: -(E['c0'][k] - E['b'][k]))
        for k in bad[:a.examples]:
            c = clips[k]
            if E['c0'][k] <= E['b'][k]: break
            cx = ctxs[str(c.i)]
            out(f'  clip {c.i}\n    true context:  ...{cx["bh"][-170:]}\n    own context:   ...{cx["c0"][-170:]}\n    said:          {" ".join(c.ref)}'
                f'\n    first guess:   {" ".join(c.texts[0])}  ({int(E["a"][k])} wrong)\n    with true:     {picks[str(c.i)]["b"]}  ({int(E["b"][k])} wrong)'
                f'\n    with own:      {picks[str(c.i)]["c0"]}  ({int(E["c0"][k])} wrong)')
        out(f'  sentences where the own-output context (draw 0) made the first guess worse: {int((E["c0"] > E["a"]).sum())}; the true text: {int((E["b"] > E["a"]).sum())}')
if a.picks: json.dump(picks, open(f'{OUT}/picks.json', 'w'))
