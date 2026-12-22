"""One method across all six schedules. Default to the last selection."""
import json
from . import HERE, stamps


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def choose(dev):
    base = 'cross_guard'
    names = ('instant', 'history', 'ranked', 'parallel', 'temporal', 'carry', 'rescue', 'deferred', base)
    modes = ('full', 'sparse', 'none')
    def value(k, mode, field='pass5'):
        return dev[mode]['scores'][k][field]
    def rank(k):
        totals = tuple(sum(value(k, m, metric) for m in modes) for metric in ('pass5', 'pass3'))
        return (*totals, -sum(dev[m]['screens'][k]['reverse_1'] for m in modes), k == base, k)
    # No loss vs the previously selected method in any of the three
    # main development conditions. Intermittent outages are stress tests.
    eligible = [k for k in names if all(value(k, m) >= value(base, m) for m in modes)]
    return max(eligible, key=rank)


def proposal():
    dev = read('development')
    return dict(source=stamps('policy.py development.json'), method=choose(dev['modes']))


def selected():
    from .replay import version
    if read('choice') != proposal() or read('development')['source'] != version():
        raise ValueError('Selection changed')
    return read('choice')['method']


if __name__ == '__main__':
    path = HERE/'choice.json'
    if not path.exists():
        path.write_text(json.dumps(proposal(), indent=2)+'\n', 'utf8', newline='\n')
    print(selected())
