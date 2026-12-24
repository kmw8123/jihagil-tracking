"""Delayed-screen ablations against the original real measurement timestamps."""
from collections import Counter
import json
import numpy as np
from field_motion.intervals import Book
from corridor_posterior import evaluate as ev
from . import delay,attribution,evaluate,read,save,stamp,check,digest,LOCAL,cache


def version():
    return stamp('delay_score.py delay.json attribution.py combined-scores.json '
            'evaluate.py ../field_motion/intervals.py ../corridor_posterior/evaluate.py '
            '../tracking/evaluate.py ../route_transfer/evaluate.py')


def frozen():
    path=LOCAL/'delay.json'
    doc=read('delay')
    check(doc['source']==delay.version() and doc['index']==digest(path),'Missing motion record')
    files=json.loads(path.read_text('utf8'))
    for s,i,d in cache.rows():
        f=LOCAL/f'delay-{s}-{i}.npz'
        check(files[f.name]==digest(f),'Changed paths')
        with np.load(f,allow_pickle=False) as a:
            np.testing.assert_array_equal(d['t'],a['t'])
            yield s,i,dict(t=a['t'],origin=a['origin'],base=a['previous'],gyro=bool(d['gyro'])),{
                          k:a[k] for k in delay.ARMS}


def main():
    src=version()
    rows=list(frozen())
    result=ev.compare(rows)
    ev.report('external',result)
    diag={k:Counter() for k in delay.ARMS}
    books={k:Book() for k in delay.ARMS}
    for s,i,d,views in rows:
        y=ev.ev.truth(s,i)
        for k,b in views.items():
            diag[k].update(attribution.partitions(d['t'],b,y,d['origin'],d['gyro'])['all'])
            books[k].add(d['t'],b,y,d['origin'])
    coverage={}
    for k,book in books.items():
        g=book.finish()['groups']
        coverage[k]={v:g[v] for v in ('adjacent','origin','context')}
        print(k,diag[k]['along_behind'],diag[k]['lateral'],diag[k]['along_ahead'],
              g['context']['change']['pass5'],g['adjacent']['over5']['pass5'])
    check(diag['previous']==read('attribution')['groups']['all'] and src==version(),'Control')
    save('delay-scores',dict(source=src,result=result,detail=evaluate.group(rows),direction=diag,
                             coverage=coverage))


if __name__=='__main__':
    main()
