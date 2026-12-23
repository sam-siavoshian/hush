"""Score runs in eval/openbench.py's format against a base run, with r6/corrector's measures: WER, change with
paired bootstrap 95% intervals over sentences and speakers, fluent-but-wrong rate, rare-word recall.

    python eval/r6_corrector_score.py --split dev BASE.jsonl RUN1.jsonl RUN2.jsonl ...
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_corrector_eval import evaluate, rare_words

ap = argparse.ArgumentParser(); ap.add_argument('--split', default='dev'); ap.add_argument('runs', nargs='+')
a = ap.parse_args()
from eval.openbench import meta
clips = {c['id']: c for c in meta(a.split)}
runs = [{json.loads(l)['id']: json.loads(l) for l in open(p)} for p in a.runs]
ids = [i for i in clips if all(i in r for r in runs)]
rows = [dict(name=i, ref=clips[i]['text'], speaker=clips[i]['speaker']) for i in ids]
first = lambda r, i: r[i]['nbest'][0]['text'] if r[i]['nbest'] else ''
base = [first(runs[0], i) for i in ids]
rare = rare_words(rows)
print(f'{len(ids)} clips of {a.split}; base {os.path.basename(a.runs[0])}')
for p, r in zip(a.runs, runs):
    e = evaluate(rows, [first(r, i) for i in ids], base, rare)
    sec = [r[i].get('sec', 0) for i in ids]
    print(f'{os.path.basename(p):45s} WER {e["wer"]:6.2f} change {e["change"]:+6.2f} [{e["ci_sent"][0]:+.2f},{e["ci_sent"][1]:+.2f}] '
          f'spk [{e["ci_spk"][0]:+.2f},{e["ci_spk"][1]:+.2f}] fluent-wrong {e["fbw"]:5.2f} rare {e["rare_recall"]:5.1f}% '
          f'{e["better"]}/{e["worse"]} sec {sum(sec) / len(sec):.2f}')
