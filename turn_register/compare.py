"""Score locked local-registration variants."""
import json
import numpy as np
from corridor_posterior import evaluate as ev
from . import transfer,cache,evaluate,read,check,stamp,digest,save,LOCAL


def version():
    return stamp('transfer.json compare.py scores.json evaluate.py ../tracking/evaluate.py '
                 '../corridor_posterior/evaluate.py')


def frozen():
    doc=read('transfer')
    path=LOCAL/'transfer.json'
    check(doc['source']==transfer.version() and doc['index']==digest(path),'Frozen outputs')
    files=json.loads(path.read_text('utf8'))
    check(len(files)==9,'Missing walk')
    for s in cache.site.SITES:
        for i,_ in enumerate(cache.site.codes(s,'validation')):
            file=LOCAL/f'transfer-{s}-{i}.npz'
            check(files[file.name]==digest(file),'Projection changed')
            with np.load(file,allow_pickle=False) as a:
                yield s,i,dict(t=a['t'],origin=a['origin'],base=a['previous']),{k:a[k] for k in transfer.ARMS}


def main():
    src=version()
    rows=list(frozen())
    result=ev.compare(rows)
    ev.report('external',result)
    control=read('scores')['result']
    stats=evaluate.group(rows)
    for g,r in result['groups'].items():
        for key in ('previous','shape'):
            check(r[key]==control['groups'][g][key],'Changed reference')
    for g,v in stats.items():
        print(g,v['previous']['points'],[m['pass5'] for m in v.values()])
    check(src==version(),'Scoring input drift')
    save('compared',dict(source=src,result=result,detail=stats))


if __name__=='__main__':
    main()
