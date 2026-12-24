"""Train more of a lip model than r6/opentrain's frozen recipe does. Needs its files (r6_opentrain_*.py, branch r6/opentrain at fee5a25)
beside this one. The same options as r6_opentrain_train.py, plus --layers top: the upper six of the twelve encoder layers.
  python eval/r6_deep_train.py --name top_3e5 --model main --layers top --lr 3e-5 --clips 5400 --evals 1800"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r6_opentrain_train as T
names = T.layer_names


def layer_names(model, layers):
    if layers != 'top': return names(model, layers)
    return [n for n, _ in model.named_parameters() if (m := re.match(r'encoder\.encoders\.(\d+)\.', n)) and int(m[1]) >= 6 or n.startswith('encoder.after_norm.')]


if __name__ == '__main__':
    os.environ['HF_HUB_OFFLINE'] = '1'; T.layer_names = layer_names; T.main()
