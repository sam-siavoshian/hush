"""Text around each LRS3 test clip, for the personal language model experiment (eval/plm_run.py).
For every clip that eval/context_build.py located in a public TED transcript (624 of 661): everything said in the
talk before the clip, and everything after it. Writes /home/user/data/plm/ctx.json. Needs /home/user/data/ctx/."""
import os, re, json, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyarrow.parquet as pq
from eval.context_lib import D
OUT = '/home/user/data/plm'; os.makedirs(OUT, exist_ok=True)
meta = json.load(open(f'{D}/meta.json'))
T = pq.read_table(f'{D}/ted.parquet').to_pylist()
norm = lambda s: re.sub(r'\s+', ' ', (s or '').replace('’', "'").replace('‘', "'"))
by_title = {}
for x in T: by_title.setdefault(x['title'], []).append(norm(x['transcript']))
out, miss, short = {}, 0, 0
for m in meta:
    if not m['ted']: continue
    key = m['ted']['w300'].strip()
    hit = [(t, t.find(key)) for t in by_title.get(m['ted']['title'], []) if key and key in t]
    if not hit: miss += 1; continue
    text, p = hit[0]; cpos = p + len(key)
    # end of the clip in the transcript: its words follow cpos (transcripts write some numbers as digits: allow a miss)
    n = len(m['ref'].split()); ws = list(re.finditer(r"[A-Za-z0-9']+", text[cpos:cpos + 40 * n + 200]))
    first = ws[0].group(0).upper().strip("'") if ws else ''
    if first != m['ref'].split()[0]: short += 1
    end = cpos + (ws[min(n, len(ws)) - 1].end() if ws else 0)
    out[m['i']] = dict(talk=m['talk'], before=text[:cpos].strip(), after=text[end:].strip(), target=text[cpos:end].strip())
json.dump(out, open(f'{OUT}/ctx.json', 'w'))
print('clips with text', len(out), 'not found', miss, 'clip start not matched exactly', short)
for i in list(out)[:300:60]:
    print(i, meta[i]['ref'], '| target in transcript:', out[i]['target'], '| before', len(out[i]['before'].split()), 'after', len(out[i]['after'].split()))
