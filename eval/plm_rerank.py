"""Does the personal model need to be inside the beam search? The same model applied afterwards: re-rank the
baseline's 10-best list with  score + 0.3 * sum over pieces of [log p_fused - log p_builtin]  (what the beam adds,
but only for the 10 finished guesses). Loads the built-in language model alone.
usage: python eval/plm_rerank.py B w300,rest '{"order":4,...}' c1   -> run_B_<arm>_<tag>-rerank.jsonl"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.plm_lib import P, arm_text, load_lm
from hush.plm import PersonalLM
split, arms, cfg, tag = sys.argv[1], sys.argv[2].split(','), json.loads(sys.argv[3]), sys.argv[4]
torch.set_num_threads(1); lm, tokens = load_lm(); eos = len(tokens) - 1; tk = PersonalLM(tokens)
base = [json.loads(l) for l in open(f'{P}/run_{split}_base.jsonl')]
outs = {arm: open(f'{P}/run_{split}_{arm}_{tag}-rerank.jsonl', 'w') for arm in arms}
with torch.no_grad():
    for x in base:
        seqs = [sum(tk.pieces(h['text']), []) for h in x['nbest']]
        if seqs:
            ys = torch.zeros(len(seqs), max(map(len, seqs)) + 1, dtype=torch.long); ys[:, 0] = eos
            for b, s in enumerate(seqs):
                for j, t in enumerate(s[:-1]): ys[b, j + 1] = t
            h, _ = lm.encoder(lm.embed(ys), lm._target_mask(ys)); lp = lm.decoder(h).log_softmax(-1)
        for arm in arms:
            p = PersonalLM(tokens, **cfg); p.add(arm_text(x['i'], arm)); nb = [dict(h) for h in x['nbest']]
            for b, (hyp, s) in enumerate(zip(nb, seqs)):
                hyp['score'] += 0.3 * sum(p.token_delta(s[max(0, k - p.order + 1):k], t, float(lp[b, k, t])) for k, t in enumerate(s))
            outs[arm].write(json.dumps(dict(i=x['i'], ref=x['ref'], nbest=sorted(nb, key=lambda h: -h['score']), sec=x['sec'])) + '\n')
