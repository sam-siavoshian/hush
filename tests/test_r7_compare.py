"""The fixed outcomes of test b, point 1."""
import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval')]
from r7_compare import outcome


def test_outcomes():
    d, R = lambda low, high: dict(low=low, high=high), dict(mean=.04)
    assert outcome(d(-.08, -.01), R, False) == 'yes' and 'does not count' in outcome(d(-.08, -.01), R, True)
    assert outcome(d(-.01, .03), R, False) == 'not there' and outcome(d(-.07, .01), R, False) == 'not shown' and outcome(d(.01, .03), R, True) == 'not there'
