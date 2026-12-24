"""Run the same field, transition, directional and motion diagnostics on paced screens."""
from collections import Counter
from . import pace,delay_score as ds,read,check,save,stamp


def main():
    src=ds.version()|stamp('pace_score.py pace.json pace.py')
    rows=list(pace.frozen())
    result=ds.ev.compare(rows)
    ds.ev.report('external',result)
    diag={k:Counter() for k in pace.ARMS}
    books={k:ds.Book() for k in pace.ARMS}
    for s,i,d,views in rows:
        y=ds.ev.ev.truth(s,i)
        for k,b in views.items():
            diag[k].update(ds.attribution.partitions(d['t'],b,y,d['origin'],d['gyro'])['all'])
            books[k].add(d['t'],b,y,d['origin'])
    coverage={}
    for k,book in books.items():
        g=book.finish()['groups']
        coverage[k]={v:g[v] for v in ('adjacent','origin','context')}
        print(k,diag[k]['along_behind'],diag[k]['lateral'],diag[k]['along_ahead'],
              g['context']['change']['pass5'],g['adjacent']['over5']['pass5'],result['display'][k]['long'])
    check(diag['previous']==read('attribution')['groups']['all'] and
          src==ds.version()|stamp('pace_score.py pace.json pace.py'),'Control')
    save('pace-scores',dict(source=src,result=result,detail=ds.evaluate.group(rows),direction=diag,
                             coverage=coverage))


if __name__=='__main__':
    main()
