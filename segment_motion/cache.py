"""Store only the selected upstream signals under private, per-condition paths."""
import json,sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import prepare as p,read,save,stamp,check,LOCAL,HERE,digest


def version():
    return p.version()|stamp('cache.py streams.json evaluation.py ../history_rank/metrics.json '
           '../route_transfer/online_check.py ../history_rank/estimator.py ../route_transfer/field.py '
           '../pressure_pair/display.py ../route_transfer/inputs.json')


def output(mode):
    check(mode in ('policy','external','phone'),'Only auxiliary development streams')
    return LOCAL/mode


def freeze(mode):
    from . import evaluation as ev
    dest=output(mode)
    check(not dest.exists() and not (HERE/('input-'+mode+'.json')).exists(),'Existing files')
    src=version()
    index=[]
    ticks=0
    records=[]
    for s,i,a,view,previous,origin in ev.walks(mode):
        check(not {'mark','POSI','f'}&set(a),'Unexpected fields')
        rows={k:a[k] for k in ('s','v','z','score','t')}
        rows.update(view=view,previous=previous,origin=origin)
        records.append((s,i,rows))
        ticks+=len(view)
        if not i:
            print(mode,s,flush=True)
    check(((len(records),ticks)==((9,14739) if mode=='external' else (63,56533)))
          and version()==src,'Coverage')
    dest.mkdir(exist_ok=False)
    for k,(s,i,rows) in enumerate(records):
        path=dest/f'{k}.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,**rows)
        index.append([s,i,digest(path)])
    f=dest/'index.json'
    with f.open('x',encoding='utf8') as writer:
        json.dump(index,writer)
    save('input-'+mode,dict(source=src,mode=mode,ticks=ticks,walks=len(index),index=digest(f)))


def walks(mode):
    dest=output(mode)
    f=dest/'index.json'
    info=read('input-'+mode)
    check(info['source']==version() and info['mode']==mode and info['index']==digest(f),'Stale inputs')
    for k,(s,i,sha) in enumerate(json.loads(f.read_text('utf8'))):
        path=dest/f'{k}.npz'
        check(digest(path)==sha,'Changed proposal file')
        with np.load(path,allow_pickle=False) as w:
            yield s,i,{name:w[name] for name in ('s','v','z','score','t')},w['view'],w['previous'],w['origin']


if __name__=='__main__':
    with threadpool_limits(limits=1):
        freeze(sys.argv[1])
