"""Open dictation-style text for the corrector study (round 6, r6/corrector).

Sentences people might mouth into a computer: chat messages, questions to an assistant, technical chat, notes.
Sources (all allow commercial use; licence recorded per line in the output):
  soda      allenai/soda              CC BY 4.0     social chat dialogues (machine-written, checked by people)
  oasst     OpenAssistant/oasst2      Apache 2.0    what people typed to an assistant (English prompts)
  wildchat  allenai/WildChat-1M       ODC-BY 1.0    what people typed to a chatbot (English user turns, non-toxic)
  dolly     databricks/databricks-dolly-15k  CC BY-SA 3.0  instructions and answers written by employees

Each line is split into sentences, normalised the way LRS3 transcripts are (upper case, words and apostrophes, no
digits), and kept if 3-20 words long. Output: /home/user/data/corr/text_<source>.txt, one sentence per line, with a
document id (so train/dev/test splits never share a document):  <doc>\t<SENTENCE>

    python eval/r6_corrector_text.py --max-docs 200000
"""
import argparse, os, re, hashlib
from datasets import load_dataset

OUT = '/home/user/data/corr'
_SPLIT = re.compile(r'(?<=[.!?])\s+|\n+')
_OK = re.compile(r"^[A-Z' ]+$")


def norm(s):
    s = s.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    s = re.sub(r"[\"(),;:!?.\-–—]", ' ', s)
    s = re.sub(r'\s+', ' ', s).strip().upper()
    s = re.sub(r"(^| )'+|'+( |$)", ' ', s).strip()
    return s if _OK.match(s or '#') else ''


def sentences(text):
    for part in _SPLIT.split(text or ''):
        if any(c in part for c in '{}<>[]=_/\\#*@$%^&|~`') or 'http' in part:
            continue  # code, markup, links: not dictated
        s = norm(part)
        if s and 3 <= len(s.split()) <= 20:
            yield s


def soda(n):
    for i, x in enumerate(load_dataset('allenai/soda', split='train', streaming=True)):
        if i >= n: break
        yield f'soda{i}', ' \n'.join(x['dialogue'])


def oasst(n):
    k = 0
    for x in load_dataset('OpenAssistant/oasst2', split='train', streaming=True):
        if x['role'] == 'prompter' and x['lang'] == 'en' and not x['deleted']:
            k += 1
            if k > n: break
            yield 'oasst' + x['message_tree_id'][:12], x['text']


def wildchat(n):
    k = 0
    for x in load_dataset('allenai/WildChat-1M', split='train', streaming=True):
        if x['language'] != 'English' or x['toxic'] or x['redacted']:
            continue
        k += 1
        if k > n: break
        yield 'wc' + x['conversation_hash'][:12], ' \n'.join(t['content'] for t in x['conversation'] if t['role'] == 'user' and len(t['content']) < 600)


def dolly(n):
    for i, x in enumerate(load_dataset('databricks/databricks-dolly-15k', split='train', streaming=True)):
        if i >= n: break
        yield f'dolly{i}', x['instruction'] + '\n' + x['response']


SOURCES = dict(soda=soda, oasst=oasst, wildchat=wildchat, dolly=dolly)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--max-docs', type=int, default=200000)
    ap.add_argument('--sources', default='soda,oasst,wildchat,dolly'); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in a.sources.split(','):
        seen, n = set(), 0
        with open(f'{OUT}/text_{name}.txt', 'w') as f:
            for doc, text in SOURCES[name](a.max_docs):
                for s in sentences(text):
                    h = hashlib.md5(s.encode()).digest()[:8]
                    if h in seen: continue
                    seen.add(h); f.write(f'{doc}\t{s}\n'); n += 1
        print(name, n, 'sentences', flush=True)
