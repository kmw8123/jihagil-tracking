"""Select only on route-excluded development walks. Keep the choice fixed."""
from . import HERE, stamps


def version():
    return stamps('select.py development.json')


def choose(dev):
    scores = {k: dev[k]['scores'] for k in ('full', 'sparse', 'none')}
    require = scores['full']['prior']['pass5']
    # First protect full reception. Rank the survivors by average hits,
    # with twice the weight given to the original reception pattern.
    def rank(k):
        totals = [sum(weight*scores[m][k][criterion] for m, weight in
                      [('full', 2), ('sparse', 1), ('none', 1)]) for criterion in ('pass5', 'pass3')]
        return (*totals, scores['full'][k]['pass5'], k)
    available = [k for k, score in scores['full'].items() if score['pass5'] >= require]
    return max(available, key=rank)


def proposal():
    from . import sv
    dev = sv.train.jsonfile(HERE/'development.json')
    return dict(source=version(), method=choose(dev['modes']))


def checked():
    from . import sv
    from .evaluate import version as experiment
    choice = sv.train.jsonfile(HERE/'choice.json')
    if choice != proposal() or sv.train.jsonfile(HERE/'development.json')['source'] != experiment():
        raise ValueError('Development decision changed')
    return choice['method']


if __name__ == '__main__':
    from . import sv
    data = proposal()
    target = HERE/'choice.json'
    if target.exists() and sv.train.jsonfile(target) != data:
        raise ValueError('Do not replace an existing selection')
    sv.train.dump(target, data)
    print(checked())
