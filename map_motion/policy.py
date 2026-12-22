"""One joint rule for all signal conditions. No look-up by route or device."""
import json
from . import HERE, stamps


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def choose(tables):
    options = []
    for kind, results in tables.items():
        rows = [results['modes'][mode] for mode in ('full', 'sparse', 'none')]
        for name in rows[0]['scores']:
            old = [r['scores']['prior'] for r in rows]
            new = [r['scores'][name] for r in rows]
            if any(b['pass5'] < a['pass5'] or b['p90_m'] > a['p90_m']*1.1+1.
                   for a, b in zip(old, new, strict=True)):
                continue
            rank = (sum(b['pass5'] for b in new), sum(b['pass3'] for b in new),
                    -sum(r['screens'][name]['reverse_1'] for r in rows),
                    name == 'prior', kind, name)
            options.append(rank)
    best = max(options)
    return dict(kind=best[-2],view=best[-1])


def proposal():
    return dict(source=stamps('policy.py development.json'), **choose(read('development')['tables']))


def selected():
    from .assess import version
    choice = read('choice')
    if (choice != proposal() or read('development')['source'] != version()
            or choice['view'] == 'prior'):
        raise ValueError('No eligible change or unfrozen inputs')
    return choice


if __name__ == '__main__':
    p = HERE/'choice.json'
    if not p.exists():
        p.write_text(json.dumps(proposal(), indent=2)+'\n','utf8', newline='\n')
    print(selected())
