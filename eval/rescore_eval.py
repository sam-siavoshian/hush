"""Measure n-best re-ranking with a causal LM, and Ollama correction, on cached LRS3 n-best lists.
Tunes weights on the first half (dev) and reports on the second half (test)."""
import sys, os, json, argparse, itertools, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jiwer
from hush.llm import NBestRescorer, OllamaCorrector

def norm(t):
    import re
    t = t.upper().replace('’', "'")
    t = re.sub(r"[^A-Z0-9' ]+", ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def W(refs, hyps):
    return jiwer.wer(refs, [h if h.strip() else '<empty>' for h in hyps])

ap = argparse.ArgumentParser(); ap.add_argument('--data', default='eval/nbest_lrs3.jsonl')
ap.add_argument('--lm', default='Qwen/Qwen2.5-1.5B'); ap.add_argument('--ollama', default='')
ap.add_argument('--topk', type=int, default=10); ap.add_argument('--ollama_n', type=int, default=50); ap.add_argument('--tag', default='rescore')
a = ap.parse_args()
L = [json.loads(l) for l in open(a.data)]
L = sorted(L, key=lambda x: x['i'])
half = len(L) // 2; dev, test = L[:half], L[half:]
if a.ollama and a.lm == 'none': test = test[:a.ollama_n]
refs = lambda S: [x['ref'] for x in S]
top1 = lambda S: [x['nbest'][0]['text'] if x['nbest'] else '' for x in S]
def oracle(S):
    out = []
    for x in S:
        c = [h['text'] for h in x['nbest'][:a.topk]] or ['']
        out.append(min(c, key=lambda h: jiwer.wer(x['ref'], h if h else '<e>')))
    return out
res = {'n_dev': len(dev), 'n_test': len(test),
       'baseline_dev': W(refs(dev), top1(dev)), 'baseline_test': W(refs(test), top1(test)),
       'oracle_test': W(refs(test), oracle(test))}
print(res, flush=True)

if a.lm != 'none':
    r = NBestRescorer(a.lm); t0 = time.time()
    for x in L:
        nb = x['nbest'][:a.topk]
        lps = r.logprobs([h['text'] for h in nb]) if nb else []
        for h, lp in zip(nb, lps): h['llm'] = float(lp)
    print('LM scoring sec/utt', round((time.time() - t0) / len(L), 2), flush=True)
    def pick(S, al, be, wd, wl):
        out = []
        for x in S:
            nb = x['nbest'][:a.topk]
            if not nb: out.append(''); continue
            f = lambda h: wd * h['scores']['decoder'] + 0.1 * h['scores']['ctc'] + wl * h['scores']['lm'] + al * h['llm'] + be * len(h['text'].split())
            out.append(max(nb, key=f)['text'])
        return out
    grid = list(itertools.product([0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0], [0, 0.5, 1.0, 2.0], [0.9], [0, 0.15, 0.3]))
    best = min(grid, key=lambda g: W(refs(dev), pick(dev, *g)))
    res.update(lm=a.lm, best=dict(zip(['alpha', 'beta', 'w_dec', 'w_rnnlm'], best)),
               rescored_dev=W(refs(dev), pick(dev, *best)), rescored_test=W(refs(test), pick(test, *best)))
    print(res, flush=True)
    json.dump([dict(ref=x['ref'], base=b, new=n) for x, b, n in zip(test, top1(test), pick(test, *best))], open(f'eval/hyps_{a.tag}.json', 'w'), indent=0)

if a.ollama:
    o = OllamaCorrector(a.ollama, timeout=90); hy = []; t0 = time.time()
    for x in test:
        try: hy.append(norm(o.correct(x['nbest'][:8])))
        except Exception as e: print('err', e); hy.append(x['nbest'][0]['text'] if x['nbest'] else '')
    res.update(ollama=a.ollama, ollama_test=W(refs(test), hy), ollama_changed=sum(norm(h) != x['nbest'][0]['text'] for h, x in zip(hy, test)), ollama_sec=round((time.time() - t0) / len(test), 1))
    # Chaplin's exact correction step (chaplin.py): its system prompt + {list_of_changes, corrected_text} schema on the 1-best
    import urllib.request
    CH_SYS = ("You are an assistant that helps make corrections to the output of a lipreading model. The text you will receive was transcribed using a video-to-text system that attempts to lipread the subject speaking in the video, so the text will likely be imperfect. The input text will also be in all-caps, although your respose should be capitalized correctly and should NOT be in all-caps.\n\nIf something seems unusual, assume it was mistranscribed. Do your best to infer the words actually spoken, and make changes to the mistranscriptions in your response. Do not add more words or content, just change the ones that seem to be out of place (and, therefore, mistranscribed). Do not change even the wording of sentences, just individual words that look nonsensical in the context of all of the other words in the sentence.\n\nAlso, add correct punctuation to the entire text. ALWAYS end each sentence with the appropriate sentence ending: '.', '?', or '!'. \n\nReturn the corrected text in the format of 'list_of_changes' and 'corrected_text'.")
    schema = {'properties': {'list_of_changes': {'type': 'string'}, 'corrected_text': {'type': 'string'}}, 'required': ['list_of_changes', 'corrected_text'], 'type': 'object'}
    hy2 = []; fails = 0
    for x in test:
        top = x['nbest'][0]['text'] if x['nbest'] else ''
        body = dict(model=a.ollama, stream=False, format=schema, options=dict(num_predict=600),
                    messages=[{'role': 'system', 'content': CH_SYS}, {'role': 'user', 'content': f'Transcription:\n\n{top}'}])
        try:
            r = urllib.request.urlopen(urllib.request.Request('http://localhost:11434/api/chat', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}), timeout=240)
            hy2.append(norm(json.loads(json.loads(r.read())['message']['content'])['corrected_text']))
        except Exception as e:
            fails += 1; hy2.append(top)
    res.update(chaplin_llm_test=W(refs(test), hy2), chaplin_llm_failures=fails)
    json.dump([dict(ref=x['ref'], base=x['nbest'][0]['text'], nbest=h, chaplin=h2) for x, h, h2 in zip(test, hy, hy2)], open(f'eval/hyps_{a.tag}_ollama.json', 'w'), indent=0)
print(json.dumps(res))
with open('eval/results.jsonl', 'a') as f: f.write(json.dumps(dict(tag=a.tag, **res)) + '\n')
