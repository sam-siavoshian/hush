"""The very clips of r6_opentrain for another machine: talk ids, times and check scores. No crops, no names, no words.

    python eval/r6_opentrain_share.py export     # here: every train and dev clip in use, with its check scores -> eval/r6_opentrain_shared.jsonl
    python eval/r6_opentrain_share.py install    # there, after `r6_opentrain_harvest.py index`: scores and the fixed held-out set -> $OT
    python eval/r6_opentrain_harvest.py run --segments eval/r6_opentrain_shared.jsonl --workers 4        # there: cut them; the recognizers write the text again
    python eval/r6_opentrain_share.py compare    # there: is everything here?
    python eval/r6_opentrain_share.py final      # here: only what the clear-video variants use, webcam and clear -> eval/r6_opentrain_final.jsonl
    LIST=eval/r6_opentrain_final.jsonl python eval/r6_opentrain_share.py install        # see r6_opentrain_rebuild.sh
"""
import os, sys, json
from urllib.parse import unquote
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT, plain_text
import r6_opentrain_data as D
SHARED = os.path.join(ROOT, 'eval', 'r6_opentrain_shared.jsonl'); LIST = os.environ.get('LIST', SHARED)
rows = lambda: [json.loads(l) for l in open(LIST)]


def export():
    T = D.talks(); ev = set(json.load(open(f'{OT}/idx/dev_eval.json'))); by, n, no = {}, {}, 0
    score = {r['id']: r for r in map(json.loads, open(f'{OT}/match.jsonl'))}
    for c in D.clips():
        if c['split'] not in ('train', 'dev'): continue
        if not plain_text(T[c['talk']], c): no += 1; continue
        s = {k: c[k] for k in ('k', 'kind', 't0', 't1', 'box', 'face', 'n') if k in c}
        s.update(split=c['split'], score={k: v for k, v in score[c['id']].items() if k in ('margin', 'loss', 'cut', 'talk_margin')}, held_out=c['id'] in ev)
        by.setdefault(c['talk'], []).append(s); n[c['split']] = n.get(c['split'], 0) + 1; n['held_out'] = n.get('held_out', 0) + s['held_out']
    with open(LIST, 'w') as f:
        for t in sorted(by): f.write(json.dumps(dict(id=t, segments=by[t])) + '\n')
    print(n, len(by), 'talks;', no, 'clips left out because the text names the speaker;', os.path.getsize(LIST), 'bytes')


def final():
    T = D.talks(); ev = set(json.load(open(f'{OT}/idx/dev_eval.json'))); no = D.study(); by, n = {}, {}; score = {r['id']: r for r in map(json.loads, open(f'{OT}/match.jsonl'))}
    old = {f"{t['id']}#{s['k']}" for t in map(json.loads, open(SHARED)) for s in t['segments'] if s['split'] == 'train'}
    for c in D.clips():
        held = c['id'] in ev and c['talk'] not in no
        if not (held or c['split'] == 'clear' or c['split'] == 'train' and c['id'] in old): continue
        s = {k: c[k] for k in ('k', 'kind', 't0', 't1', 'box', 'face', 'n') if k in c}
        s.update(split=c['split'], score={k: v for k, v in score[c['id']].items() if k in ('margin', 'loss', 'cut', 'talk_margin')}, held_out=held)
        by.setdefault(c['talk'], []).append(s); n[c['split']] = n.get(c['split'], 0) + 1
    with open(os.path.join(ROOT, 'eval', 'r6_opentrain_final.jsonl'), 'w') as f:
        for t in sorted(by): f.write(json.dumps(dict(id=t, page=T[t]['page'], url=T[t]['url'], segments=by[t])) + '\n')
    print(n, len(by), 'recordings')


def install():
    os.makedirs(f'{OT}/idx', exist_ok=True); ev = []
    films = [dict(id=t['id'], source='NASA', licence='Public domain (NASA media usage guidelines)', url=t['url'], page=t['page'], room='nasa/' + unquote(t['page'].split('/details/')[1]), title='', persons=[], date='')
             for t in rows() if t['id'].startswith('nasa_')]
    if films: json.dump(films, open(f'{OT}/idx/nasa.json', 'w'))
    with open(f'{OT}/match.jsonl', 'w') as f:
        for t in rows():
            for s in t['segments']:
                i = f"{t['id']}#{s['k']}"; f.write(json.dumps(dict(s['score'], id=i)) + '\n')
                if s['held_out']: ev.append(i)
    open(f'{OT}/lag.jsonl', 'a').close()                                       # talks out of step are not in the list
    json.dump(ev, open(f'{OT}/idx/dev_eval.json', 'w')); print(len(ev), 'held-out clips')


def compare():
    want = {f"{t['id']}#{s['k']}": s for t in rows() for s in t['segments']}; have = {c['id']: c for c in D.clips()}
    print(len(want), 'wanted,', len(set(want) - set(have)), 'missing', sorted(set(want) - set(have))[:10], '|', sum(want[i]['n'] != have[i]['n'] for i in set(want) & set(have)), 'of another length |', len(set(have) - set(want)), 'extra')


if __name__ == '__main__':
    globals()[sys.argv[1]]()
