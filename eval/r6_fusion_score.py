"""Step 2: log-probabilities of the plain search's finished sentences (the first 50) after every context, from
hush.fusion.WordTree -> /home/user/data/r6/fusion/score_<split>.jsonl {"i", "lp": {arm: [[words, end], ...]}}. Everything about
re-ranking (weights, list length, gate) is then computed by eval/r6_fusion_rep.py without a model.
Arms: b true text, bh the same as Hush types it, c0 Hush's own output (simulated), x text of another talk, e nothing, n neutral text."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_fusion_lib import *
from hush.fusion import WordTree
from hush.llm import NBestRescorer


TOP_TEXTS = int(os.environ.get('TOP', 50))
ARMS = os.environ.get('ARMS', 'e,n,b,c0,x').split(',')


def load_tree(tokens):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.environ['HF_HUB_OFFLINE'] = '1'
    name = 'Qwen/Qwen2.5-0.5B'
    return WordTree(AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval(), AutoTokenizer.from_pretrained(name), tokens)


def known(split):
    """(clip, arm, text) -> scores from the lists of the first search at 0.3, for the lists at 0.15 that share most sentences"""
    k = {}
    if split.islower():
        lp = {x['i']: x['lp'] for x in map(json.loads, open(f'{R}/score_{split.upper()}.jsonl'))}
        for x in map(json.loads, open(f'{R}/base_{split.upper()}.jsonl')):
            for arm, v in lp.get(x['i'], {}).items(): k.update({(x['i'], arm, h['text']): s for h, s in zip(x['nbest'], v)})
    return k


def score_texts(tree, node, texts):
    """[(log P(words), log P(end))] of sentences after a node; words are read level by level, all sentences at once."""
    st = [(node, 0.0)] * len(texts); ws = [t.split() for t in texts]
    for d in range(max(map(len, ws), default=0)):
        live = [k for k, w in enumerate(ws) if len(w) > d]
        tree.prepare([(st[k][0], ws[k][d], True) for k in live])
        for k in live:
            lp, nd = tree.word(st[k][0], ws[k][d]); st[k] = (nd, st[k][1] + lp)
    return [[round(a, 3), round(tree.ends[n], 3)] for n, a in st]


if __name__ == '__main__':
    split = sys.argv[1]; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
    out = f'{R}/score_{split}.jsonl'; done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
    ctxs = json.load(open(CTX)); tree = load_tree(token_list()); old = known(split)
    fixed = {'e': tree.root(''), 'n': tree.root(NEUTRAL)}; m0 = tree.mark()
    for l in shard(open(f'{R}/base_{split}.jsonl').readlines()):
        x = json.loads(l); i = x['i']
        if i in done: continue
        t = time.time(); texts = [h['text'] for h in x['nbest'][:TOP_TEXTS]]; lp = {}
        for arm in ARMS:
            node = fixed.get(arm); c = ctxs[str(i)].get(arm)
            if node is None and not c: continue
            got = {t: old[i, arm, t] for t in texts if (i, arm, t) in old}; new = [t for t in texts if t not in got]
            if new:
                if node is None: node = tree.root(NBestRescorer.last_words(c))
                m1 = tree.mark(); got.update(zip(new, score_texts(tree, node, new))); tree.rewind(m1)
            lp[arm] = [got[t] for t in texts]
        tree.rewind(m0)
        append(out, dict(i=i, lp=lp)); print(i, len(texts), round(time.time() - t, 2), 's', flush=True)
