"""Fix one method using development only. Preserve prior on ties."""
import json
from . import HERE, stamps

PRIMARY=('full','sparse','none')
METHODS=('prior','scalar','vector','learned','rotate','stale')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def choose(tables):
    rows=[tables[k] for k in PRIMARY]
    ranks={}
    for name in METHODS:
        old=[r['scores']['prior'] for r in rows]
        new=[r['scores'][name] for r in rows]
        if any(b['pass5']<a['pass5'] or b['p90_m']>a['p90_m']*1.10+1.
               for a,b in zip(old,new,strict=True)):
            continue
        ranks[name]=[sum(s['pass5'] for s in new),sum(s['pass3'] for s in new),
                     -sum(r['screens'][name]['reverse_1'] for r in rows)]
    return dict(eligible=ranks,selected=max(ranks,key=ranks.get))


def proposal():
    return dict(source=stamps('policy.py development.json'),**choose(read('development')['modes']))


def selected():
    saved=read('choice')
    if saved!=proposal():
        raise ValueError('Modified choice')
    return saved['selected']


if __name__=='__main__':
    p=HERE/'choice.json'
    if not p.exists():
        p.write_text(json.dumps(proposal(),indent=2)+'\n','utf8',newline='\n')
    print(selected())
