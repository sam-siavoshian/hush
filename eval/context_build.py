"""Build discourse context for the LRS3 test clips in /home/user/data/lrs3test/p0.parquet (which has no talk ids).
  * talk / utterance ids: recovered by matching each label to the public LRS3 test manifest (test.tsv + test.wrd,
    fairseq style, from the HF dataset zhaoyang9425/Custom-LRS3).
  * true preceding text: each talk is located in a public TED transcript dump (HF qingy2024/TED-Transcripts), and
    the text just before the clip is cut out (1, 2, 3 sentences back, and the last ~100 words).
Writes /home/user/data/ctx/meta.json: one record per parquet clip.
Files are fetched once into /home/user/data/ctx/ (see URLS)."""
import os, re, json, collections, urllib.request
import pyarrow.parquet as pq
D = '/home/user/data/ctx'
URLS = {'test.tsv': 'https://huggingface.co/datasets/zhaoyang9425/Custom-LRS3/resolve/main/test.tsv',
        'test.wrd': 'https://huggingface.co/datasets/zhaoyang9425/Custom-LRS3/resolve/main/test.wrd',
        'ted.parquet': 'https://huggingface.co/datasets/qingy2024/TED-Transcripts/resolve/main/data/train-00000-of-00001.parquet'}
os.makedirs(D, exist_ok=True)
for k, u in URLS.items():
    if not os.path.exists(f'{D}/{k}'): urllib.request.urlretrieve(u, f'{D}/{k}')

clips = pq.read_table('/home/user/data/lrs3test/p0.parquet', columns=['idx', 'label']).to_pylist()
ids = [l.split('\t')[0] for l in open(f'{D}/test.tsv').read().splitlines()[1:]]
wrd = [w.strip() for w in open(f'{D}/test.wrd').read().splitlines()]
by_text = collections.defaultdict(list)
for i, w in zip(ids, wrd): by_text[w].append(i)
talk_utts = collections.defaultdict(list)          # talk -> [(utt number, text)] for all 1321 test utterances
for i, w in zip(ids, wrd): talk_utts[i.split('/')[1]].append((int(i.split('/')[2]), w))

# --- resolve each parquet clip to an id (a few labels occur in more than one talk: use neighbours in the parquet) ---
res = [None] * len(clips)
for k, r in enumerate(clips):
    c = by_text[r['label'].strip()]
    if len(c) == 1: res[k] = c[0]
for k, r in enumerate(clips):
    if res[k] is None:
        c = by_text[r['label'].strip()]
        near = collections.Counter(res[j].split('/')[1] for j in range(max(0, k - 8), min(len(clips), k + 9)) if res[j])
        res[k] = max(c, key=lambda i: near[i.split('/')[1]])

# --- TED transcripts: word list with character offsets into the original text ---
def words(text):
    text = text.replace('’', "'").replace('‘', "'")
    out = []
    for m in re.finditer(r"[A-Za-z0-9']+", text):
        w = m.group(0).lower().strip("'")
        if w: out.append((w, m.start()))
    return text, out
T = pq.read_table(f'{D}/ted.parquet').to_pylist()
TW = [words(x['transcript'] or '') for x in T]
TJ = [' ' + ' '.join(w for w, _ in ws) + ' ' for _, ws in TW]

def find_all(k, utt):
    """word indices at which utt occurs in transcript k"""
    s, out, p = ' ' + utt + ' ', [], 0
    while True:
        p = TJ[k].find(s, p)
        if p < 0: return out
        out.append(TJ[k].count(' ', 0, p + 1) - 1); p += 1

talk_tr = {}
for talk, utts in talk_utts.items():
    cnt = collections.Counter()
    for _, w in utts:
        if len(w.split()) >= 5:
            for k in range(len(T)):
                if ' ' + w + ' ' in TJ[k]: cnt[k] += 1
    if cnt: talk_tr[talk] = cnt.most_common(1)[0][0]

def sentences_before(text, pos, n):
    """the n sentences before character pos, plus the start of the sentence that pos is in (if pos is mid-sentence)"""
    left = text[:pos]
    ends = [m.end() for m in re.finditer(r'[.?!]["\')\]]*\s+', left)]
    starts = [0] + ends
    cur = starts[-1]                               # start of the sentence containing pos
    first = starts[max(0, len(starts) - 1 - n)]
    return re.sub(r'\s+', ' ', left[first:]).strip(), bool(left[cur:].strip())

pos_of = {}
for talk, k in talk_tr.items():
    last = -1
    for n, w in sorted(talk_utts[talk]):
        occ = find_all(k, w)
        if not occ: continue
        p = next((o for o in occ if o > last), occ[0]); pos_of[(talk, n)] = p; last = p

meta = []
for k, r in enumerate(clips):
    talk, n = res[k].split('/')[1], int(res[k].split('/')[2])
    m = dict(i=k, id=res[k], talk=talk, utt=n, ref=r['label'].strip().upper(), ted=None)
    if (talk, n) in pos_of:
        text, ws = TW[talk_tr[talk]]; cpos = ws[pos_of[(talk, n)]][1]
        c = {f's{j}': sentences_before(text, cpos, j)[0] for j in (1, 2, 3)}
        c['mid'] = sentences_before(text, cpos, 1)[1]
        wp = pos_of[(talk, n)]; c['w100'] = re.sub(r'\s+', ' ', text[ws[max(0, wp - 100)][1]:cpos]).strip()
        c['w300'] = re.sub(r'\s+', ' ', text[ws[max(0, wp - 300)][1]:cpos]).strip()
        c['title'] = T[talk_tr[talk]]['title']
        m['ted'] = c
    # earlier test snippets of the same talk (true text), and which of them are clips in this parquet
    m['snip_true'] = [w for nn, w in sorted(talk_utts[talk]) if nn < n]
    meta.append(m)
idx_of = {m['id']: m['i'] for m in meta}
for m in meta:
    m['snip_clips'] = [idx_of[f"test/{m['talk']}/{nn:05d}"] for nn, _ in sorted(talk_utts[m['talk']]) if nn < m['utt'] and f"test/{m['talk']}/{nn:05d}" in idx_of]
json.dump(meta, open(f'{D}/meta.json', 'w'), indent=0)
print('clips', len(meta), 'talks', len({m['talk'] for m in meta}), 'with TED transcript context', sum(m['ted'] is not None for m in meta),
      'non-empty s1', sum(bool(m['ted'] and m['ted']['s1']) for m in meta), 'mid-sentence', sum(bool(m['ted'] and m['ted']['mid']) for m in meta),
      'with earlier snippet in parquet', sum(bool(m['snip_clips']) for m in meta))
for m in meta[:400:37]: print(m['i'], m['id'], '|', m['ref'], '| S2:', m['ted'] and m['ted']['s2'][-200:], '| mid', m['ted'] and m['ted']['mid'])
