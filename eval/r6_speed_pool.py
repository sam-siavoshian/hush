"""Language-model weight 0.15 against 0.3 on the 38 dev clips that were added after 0.15 was chosen (the first 92 dev clips
chose it): words and errors per speaker, for a pooled test. Both models, 32-bit, beam 20, encoder outputs as cached.
    python eval/r6_speed_pool.py"""
import collections, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from eval.r6_speed_curve import ENC, OB, norm
from hush.ensemble import SECOND_MODEL
from hush.recognizer import Recognizer

if __name__ == '__main__':
    torch.set_num_threads(4); N = norm('')
    old = [json.loads(l) for l in subprocess.check_output(['git', '-C', OB, 'show', 'e65a7a6:eval/openbench/dev.jsonl'], text=True).splitlines()]
    key = lambda c: (c['start'], c['end'], c['text']); had = {key(c) for c in old}     # ids were renamed since, clips were not
    first = set(open(f'{OB}/eval/openbench/dev_first130.txt').read().split())
    dev = [c for c in map(json.loads, open(f'{OB}/eval/openbench/dev.jsonl')) if c['id'] in first]
    new = [c for c in dev if key(c) not in had]; before = {c['speaker'] for c in dev if key(c) in had}
    print(f'{len(dev)} first dev clips, {len(old)} chose the weight, {len(new)} added later'); assert len(new) == 38
    rec = Recognizer(beam=20, second_model=SECOND_MODEL); S = collections.defaultdict(lambda: [0, 0, 0, 0])
    for c in new:
        e = torch.load(f'{ENC}/{c["id"]}.pt'); ref = N.normalize(c['text']); s = S[c['speaker']]; s[0] += 1; s[1] += len(ref.split())
        for i, w in enumerate((0.3, 0.15)):
            rec.beam_search.weights['lm'] = w; h = rec.decode(e); s[2 + i] += N.edits(ref, N.normalize(h[0]['text']) if h else '')
    print('speaker, clips, words, errors at 0.3, errors at 0.15, also among the 92')
    for k, v in S.items(): print(k, *v, 'yes' if k in before else 'no')
    print('all', *map(sum, zip(*S.values())))
