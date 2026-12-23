"""Correction 2: clips whose spoken words name a living person leave the public lists (the words are the test, so they cannot be masked), and first names
of people addressed in the `context` field are masked. Chosen by reading every capitalised word of the references, not by WER. The sealed list stays as it is.

  python eval/r6_openbench_correct2.py [--dry]
"""
import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import LISTS
from eval.r6_openbench_build import B
OUT = set('''fosdem21-embedded-linux-license-compliance-140279 fosdem21-hatchet-160885 fosdem21-introtothepowerdevroom-059913 fosdem21-ttddatascience-149867
nasa-0cce44ac-003640 nasa-0cce44ac-327025 nasa-14237fc3-013570 nasa-9ef40caf-287396
fosdem21-teallua-001781 fosdem21-postgresql-improve-your-indexes-141485 fosdem21-postgresql-improve-your-indexes-160770 nasa-2dcec44a-004708'''.split())
WORDS = set('will mark rich art max may june april august grant frank bill grace hope faith joy dean pat rob drew sue ray jack guy miles chase cliff dale glen lane reed cole hunter mason carter page chip van von del las los linux open web gnu day north south east west new york paris berlin london france germany free java ruby perl red hat black brown white green gray long young king small little best love sun moon earth mars'.split())
LEAD = r"((?:[Tt]hank you(?: so much| very much)?(?: for [a-z ]{2,30})?|[Tt]hanks(?: a lot)?|[Hh]i|[Hh]ello|[Hh]ey|[Ww]elcome(?: back)?|[Qq]uestions? (?:from|by)|another one from|[Oo]ver to|back to you|[Ss]o|[Oo]kay|[Aa]ll right|[Yy]eah|[Ww]e have|[Ll]ike|[Aa]s|and|with|from|by|[Mm]y name is|I'm|I am|[Tt]his is),? )([A-Z][a-z\u00c0-\u017f]{2,})(?=[ ,.?!'])"


def firsts():
    import xml.etree.ElementTree as ET
    N = {q.text.split()[0].lower() for q in ET.parse(f'{B}/fosdem21.xml').iter('person')}
    return (N | set('lori dan mike steve john david sarah emily jim kate tom joe chris anna mary laura susan karen lisa amy jessica jennifer megan rachel nicole'.split())) - WORDS


if __name__ == '__main__':
    N = firsts(); dry = '--dry' in sys.argv
    for s in ('dev', 'report'):
        p = f'{LISTS}/{s}.jsonl'; C = [json.loads(l) for l in open(p)]; K = [c for c in C if c['id'] not in OUT]; n = 0
        for c in K:
            for k in ('context', 'written'):
                m = re.sub(LEAD, lambda q: q.group(1) + ('[name]' if q.group(2).lower() in N else q.group(2)), c[k])
                m = re.sub(r"\b([A-Z][a-z\u00c0-\u017f]{2,})((?: [A-Z][a-z\u00c0-\u017f]+)?)(?='s\b|\b)", lambda q: '[name]' if q.group(1).lower() in N else q.group(0), m)   # known first names anywhere, with a surname
                m = re.sub(r"\[name\] [A-Z][a-z]+(?='s|[,.?!])", '[name]', m)
                if m != c[k]:
                    n += 1
                    if dry: print(s, k, '|', '; '.join(set(re.findall(r"[A-Z][a-z\u00c0-\u017f]+(?: [A-Z][a-z]+)?", c[k])) - set(re.findall(r"[A-Z][a-z\u00c0-\u017f]+(?: [A-Z][a-z]+)?", m))))
                    c[k] = m
        print(f'{s}: {len(C)} -> {len(K)} clips, {len({c["speaker"] for c in C})} -> {len({c["speaker"] for c in K})} speakers; {n} fields masked')
        if not dry:
            open(p, 'w').write(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in K))
            if s == 'dev': q = f'{LISTS}/dev_first130.txt'; L = [i for i in open(q).read().split() if i not in OUT]; open(q, 'w').write('\n'.join(L) + '\n')
