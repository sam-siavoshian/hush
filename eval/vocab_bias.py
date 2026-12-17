"""Personal vocabulary on hard sentences (LRS3 test clips 300-499). The 'user vocabulary' is every rare word in those
sentences (a word the model's 5000-piece vocabulary has to spell from 2+ pieces) plus as many rare words from OTHER
sentences (clips 0-199) as distractors, like a real list where most words are not in any given sentence.
'distractors only' measures the harm when none of the listed words is said."""
import sys, os, json, time, argparse, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, jiwer, sentencepiece as spm
from eval.bench import load_clips
from hush.recognizer import Recognizer
from hush.bias import SPM

ap = argparse.ArgumentParser(); ap.add_argument('--configs', default='none,both_1,both_2,both_3,distract_2')
ap.add_argument('--ensemble', action='store_true', help='two models voting (hush/ensemble.py)'); a = ap.parse_args()
torch.set_num_threads(4)
sp = spm.SentencePieceProcessor(model_file=SPM)
refs_B = [r.strip() for _, r in load_clips(200, 300)]; refs_A = [r.strip() for _, r in load_clips(200, 0)]
rare = lambda refs: sorted({w for r in refs for w in r.split() if len(sp.encode(w)) >= 2 and len(w) > 3})
target = rare(refs_B); distract = [w for w in rare(refs_A) if w not in set(target)][:len(target)]
print('target words', len(target), 'distractors', len(distract), 'e.g.', target[:12], flush=True)
if a.ensemble:
    from hush.ensemble import SECOND_MODEL
    c = torch.load('/home/user/data/enc2_cache_300_200.pt'); encs = list(zip(c['e1'], c['e2']))
    rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True)
else:
    encs = torch.load('/home/user/data/enc_cache_300_200.pt')['plain']
    rec = Recognizer(beam=20)
tset = set(target)
def recall(hyps):
    hit = tot = 0
    for r, h in zip(refs_B, hyps):
        hw = h.split()
        for w in r.split():
            if w in tset: tot += 1; hit += w in hw
    return hit / max(tot, 1)
def n_listed(texts, words):
    from hush.adapt import normalize_text
    ws = [normalize_text(w) for w in words]
    return sum(len(re.findall(r'\b' + re.escape(w) + r'\b', t)) for t in texts for w in ws if w)


for name in a.configs.split(','):
    words, wt = [], 0
    if name != 'none':
        kind, wt = name.split('_'); wt = float(wt)
        if kind == 'dev':  # the built-in software pack: almost none of these words are said in these sentences
            from hush.bias import pack_words
            words = pack_words('dev')
        else:
            words = target + distract if kind == 'both' else distract
    rec.set_vocabulary(words, wt); t0 = time.time()
    with torch.no_grad():
        hyps = [(rec.decode(e, 1) or [{'text': ''}])[0]['text'] for e in encs]
    out = dict(tag=f'vocab_{name}' + ('_ens' if a.ensemble else ''), n=len(encs), n_words=len(words), wer=round(jiwer.wer(refs_B, [h or '<e>' for h in hyps]), 4),
               rare_word_recall=round(recall(hyps), 3), listed_said=n_listed(refs_B, words), listed_typed=n_listed(hyps, words), sec_per_clip=round((time.time() - t0) / len(encs), 2))
    print(json.dumps(out), flush=True)
    with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(out) + '\n')
