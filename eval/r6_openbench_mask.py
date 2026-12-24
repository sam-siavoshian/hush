"""Take names of people out of the published `context` and `written` fields where the speaker introduces somebody: "my name is ...", "I'm First Last",
"thank you, First Last". The spoken reference (`text`) cannot be masked: its words are the test. Clips, times and `text` stay as they are.

  python eval/r6_openbench_mask.py [--dry]
"""
import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import LISTS
from eval.r6_openbench_build import B
CAP = r"(?!I'|I\b)[A-Z][a-zA-Z\u00c0-\u017f'\-]+\.?"; NOT = set('I The A An And But So We You He She It They This That Yes No Yeah Okay OK Hello Hi NASA FOSDEM Good Welcome Today Thank Thanks Chief Dr Mr Ms Mrs'.split())
people = set()
if os.path.exists(f'{B}/fosdem21.xml'):
    import xml.etree.ElementTree as ET
    people = {q.text.strip() for q in ET.parse(f'{B}/fosdem21.xml').iter('person') if len(q.text.split()) > 1}
RULES = [re.compile(r"((?:[Mm]y name is|[Mm]y name's|[Nn]ame is)\s+)(" + CAP + r"(?:\s+" + CAP + r"){0,2})"), re.compile(r"((?:I'm|I am|[Tt]his is|[Hh]ere is|[Jj]oined by|[Tt]hank you,?|[Tt]hanks,?|[Ww]elcome,?|with me is|[Dd]r\.|[Mm]r\.|[Mm]s\.)\s+)(" + CAP + r"\s+" + CAP + r")")]


def mask(t):
    for n in people: t = re.sub(r'\b' + re.escape(n) + r'\b', '[name]', t, flags=re.I)
    for r in RULES: t = r.sub(lambda m: m.group(1) + '[name]' + ('.' if m.group(2).endswith('.') else '') if m.group(2).split()[0].strip('.') not in NOT else m.group(0), t)
    return t


if __name__ == '__main__':
    for s in ('dev', 'report'):
        p = f'{LISTS}/{s}.jsonl'; C = [json.loads(l) for l in open(p)]; n = 0
        for c in C:
            for k in ('context', 'written'):
                m = mask(c[k])
                if m != c[k]:
                    n += 1
                    if '--dry' in sys.argv:
                        for q in re.finditer(r'.{0,28}\[name\].{0,12}', m): print(s, k, '|', q.group(0))
                    c[k] = m
        print(s, n, 'fields masked')
        if '--dry' not in sys.argv: open(p, 'w').write(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in C))
