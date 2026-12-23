"""Speech text the LLM cannot have read, and older text of the same kind that it may have: transcripts of NASA's podcasts (US
government work, public domain) of 2018-2020 and of 2026 (Qwen2.5 was released in September 2024). -> /home/user/data/r6/fusion/leak/nasa.json"""
import json, re, html, time, subprocess
API = 'https://www.nasa.gov/wp-json/wp/v2/podcast'
out = {}
for name, a, b in (('nasa-old', '2018-01-01T00:00:00', '2020-12-31T00:00:00'), ('nasa-new', '2026-01-01T00:00:00', '2026-12-31T00:00:00')):
    out[name] = []
    for page in range(1, 5):
        u = f'{API}?after={a}&before={b}&per_page=10&page={page}&_fields=date,slug,content'
        r = subprocess.run(['curl', '-s', '-m', '60', u], capture_output=True, text=True).stdout
        try: items = json.loads(r)
        except Exception: break
        if not isinstance(items, list): break
        for x in items:
            t = re.sub(r'<(script|style).*?</\1>', ' ', x['content']['rendered'], flags=re.S)
            paras = [html.unescape(re.sub(r'<[^>]+>', '', p)).strip() for p in re.split(r'</p>|<br\s*/?>', t)]
            says = [re.sub(r'^[A-Z][^:]{1,40}:\s*', '', p) for p in paras if re.match(r'^[A-Z][^:]{1,40}:\s', p)]   # "Host: ..." lines only
            says = [re.sub(r'\s+', ' ', re.sub(r'\[[^\]]*\]|\([^)]{0,30}\)', ' ', s)) for s in says if len(s.split()) >= 60]
            if len(says) >= 5: out[name].append(dict(date=x['date'], slug=x['slug'], says=says))
        time.sleep(1)
    print(name, len(out[name]), 'episodes', sum(len(s.split()) for e in out[name] for s in e['says']), 'words')
json.dump(out, open('/home/user/data/r6/fusion/leak/nasa.json', 'w'))
