"""Choose one policy per experiment, never a route/phone‐specific method."""
from . import HERE, read, stamps

PRIMARY=('full','sparse','none')
NAMES=('prior','cloud','mix','off','trained')


def choose(modes):
    ranks={}
    for name in NAMES:
        totals=[0,0,0]
        for k in PRIMARY:
            t=modes[k]
            a,b=t['scores']['prior'],t['scores'][name]
            if b['pass5']<a['pass5'] or b['p90_m']>1.1*a['p90_m']+1.:
                break
            totals=[totals[0]+b['pass5'],totals[1]+b['pass3'],
                    totals[2]-t['screens'][name]['reverse_4']]
        else:
            ranks[name]=totals
    return dict(options=ranks,view=max(ranks,key=ranks.get))


def propose():
    return dict(source=stamps('decision.py development.json preference.json'),
                **choose(read('development')['methods']['angle']['modes']))


def selected():
    if read('choice')!=propose():
        raise ValueError('Changed selection')
    return read('choice')['view']


if __name__=='__main__':
    import json
    file=HERE/'choice.json'
    if not file.exists():
        file.write_text(json.dumps(propose(),indent=2)+'\n','utf8',newline='\n')
    print(selected())
