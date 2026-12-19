"""Shared pieces for the context re-ranking experiment (eval/context_score.py, eval/context_rescore.py)."""
import os, re, json, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hush.llm import to_sentence_case
D = '/home/user/data/ctx'
SETUPS = {  # name -> list of n-best files (first that has clip i wins)
    'single': ['eval/nbest_lrs3.jsonl', '/home/user/data/nbest2/base_300_200.jsonl', f'{D}/nbest_single_rest.jsonl'],
    'prod50': [f'{D}/nbest_prod_beam50.jsonl'],   # two models voting, beam 50, 50-best (eval/context_nbest_enc.py)
    'prod': ['/home/user/data/usr/nbest_prod_0_200.jsonl', '/home/user/data/usr/nbest_prod_300_200.jsonl', f'{D}/nbest_prod_rest.jsonl'],
}

def load_nbest(setup, topk=10):
    """{clip index: record}; records without an 'i' field (base_300_200) are numbered from 300 in file order."""
    out = {}
    for path in SETUPS[setup]:
        if not os.path.exists(path): continue
        for k, l in enumerate(open(path)):
            try: x = json.loads(l)
            except Exception: continue          # a line still being written by another job
            i = x.get('i', 300 + k)
            if i in out: continue
            x['i'] = i; x['ref'] = x['ref'].strip().upper(); x['nbest'] = x['nbest'][:topk]; out[i] = x
    return out

def clean_ctx(s):
    s = re.sub(r'\([^)]{0,40}\)', ' ', s)       # (Laughter), (Applause)
    return re.sub(r'\s+', ' ', s).strip()

def corrupt(text, rate, seed, vocab):
    """Simulated lip-reading noise for a context: ~rate of the words substituted (70%), dropped (20%) or doubled by a
    random common word (10%); punctuation and case of untouched words stay."""
    rng = random.Random(seed); out = []
    for w in text.split():
        if rng.random() < rate:
            r = rng.random()
            if r < 0.7: out.append(rng.choice(vocab))
            elif r < 0.9: continue
            else: out += [w, rng.choice(vocab)]
        else: out.append(w)
    return ' '.join(out)

def contexts(meta, nb, kinds):
    """{(clip i, kind): context string}. Kinds:
       none | s1 s2 s3 w100 w300 (true text of the talk just before the clip) | s2n25 s2n50 w100n25 (the same with simulated errors in 25/50% of the words) | w100b25 (errors in bursts)
       snipT (true text of up to 3 earlier test clips of the same talk) | snipS (system top-1 of those clips)
       title (talk title only)"""
    from wordfreq import top_n_list
    vocab = top_n_list('en', 3000)
    out = {}
    for m in meta:
        i = m['i']
        for k in kinds:
            c = ''
            if k in ('s1', 's2', 's3', 'w100', 'w300') and m['ted']: c = clean_ctx(m['ted'][k])
            elif k.startswith('s2n') and m['ted']: c = corrupt(clean_ctx(m['ted']['s2']), int(k[3:]) / 100, i, vocab)
            elif k == 'w100n25' and m['ted']: c = corrupt(clean_ctx(m['ted']['w100']), 0.25, i, vocab)
            elif k == 'w100b25' and m['ted']:      # bursty: 55% of the context sentences are perfect, the others get 55% of words wrong (25% overall)
                rng = random.Random(1000 + i); parts = re.split(r'(?<=[.?!]) +', clean_ctx(m['ted']['w100']))
                c = ' '.join(p if rng.random() < 0.55 else corrupt(p, 0.55, rng.random(), vocab) for p in parts)
            elif k == 'title' and m['ted']: c = 'Talk: "' + m['ted']['title'] + '".'
            elif k in ('snipT', 'snipS'):
                prev = [j for j in m['snip_clips'] if j in nb][-3:]
                if k == 'snipT': c = ' '.join(to_sentence_case(nb[j]['ref']) + '.' for j in prev)
                else: c = ' '.join(to_sentence_case(nb[j]['nbest'][0]['text']) + '.' for j in prev if nb[j]['nbest'])
            out[(i, k)] = c
    return out

def surface(text, mid=False):
    """how a hypothesis is written after a context: sentence case + full stop (as hush.llm does); lower-case start mid-sentence"""
    s = to_sentence_case(text)
    if mid and s and not s.startswith(('I ', "I'")): s = s[0].lower() + s[1:]
    return s + '.'
