"""Round 7 split: no data needed (the table is replaced by an invented one)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval import r7_grid as G


def test_split_keeps_both_voices_of_a_sentence_together(monkeypatch):
    codes = [a + b + c + d + e + f for a in 'bl' for b in 'bg' for c in 'ab' for d in 'xyz' for e in '1' for f in 'an']
    T = {f's{i}': [dict(id=f's{i}_{v}_{c}', cond=v, code=c, text=G.words(c)) for v in 'lp' for c in codes] for i in range(54)}
    monkeypatch.setattr(G, 'table', lambda: T)
    g = [set(G.people(x)) for x in ('train', 'tune', 'test')]
    assert [len(x) for x in g] == [34, 10, 10] and len(set.union(*g)) == 54
    parts = [{r['code'] for r in G.items('s3', p, False)} for p in ('test', 'known', 'silent')]
    assert [len(p) for p in parts] == [15, 10, 23] and len(set.union(*parts)) == 48
    assert len(G.items('s3', 'test', False)) == 30


def test_grammar():
    assert [len(w) for w in G.WORDS] == [4, 4, 4, 25, 10, 4] and G.words('pbbj3n') == ['PLACE', 'BLUE', 'BY', 'J', 'THREE', 'NOW']
