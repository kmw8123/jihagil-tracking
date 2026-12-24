"""Same denominator, including missing estimates and transitions, across registered displays."""
from corridor_posterior import evaluate as ev
from field_motion.intervals import Book
from . import chain,replay,compare,joint,evaluate,read,save,check,stamp


def version(name):
    return stamp('audit.py joint.py chain.py '+name+'.json ../field_motion/intervals.py '
                 '../corridor_posterior/evaluate.py ../tracking/evaluate.py evaluate.py '
                 '../route_transfer/evaluate.py ../tracking/train.py')


def score(name,arms):
    src=version(name)
    items=[]
    for s,i,a in joint.sealed(name):
        items.append((s,i,dict(t=a['t'],origin=a['origin'],base=a['previous']),{k:a[k] for k in arms}))
    result=ev.compare(items)
    ev.report('external',result)
    stats=evaluate.group(items)
    books={k:Book() for k in arms}
    for s,i,d,paths in items:
        y=ev.ev.truth(s,i)
        for k,b in books.items():
            b.add(d['t'],paths[k],y,d['origin'])
    coverage={}
    for k,b in books.items():
        a=b.finish()
        g=a['groups']
        check(a['all']==g['mode']['unknown']==g['facility']['unknown'],'Undocumented mode')
        coverage[k]={v:g[v] for v in ('context','adjacent','origin')}
        table=result['groups']['all'][k]
        check(table['pass5']==a['all']['pass5'] and table['pass3']==a['all']['pass3'] and
            table['floor']==a['all']['pass5']+a['all']['horizontal_miss'] and
            table['change5']==g['context']['change']['pass5'],'Field parity')
    for g,v in stats.items():
        print(name,g,v['previous']['points'],[r['pass5'] for r in v.values()])
    check(src==version(name),'Changed results')
    save(name+'-scores',dict(source=src,result=result,detail=stats,coverage=coverage))


if __name__=='__main__':
    import sys
    name,=sys.argv[1:]
    score(name,{'chain':chain.ARMS,'combined':joint.ARMS}[name])
