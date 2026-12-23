"""Paired replay for distant corrections and the three extra survey sites."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import external as ext,recover,evaluate as e,source,read,save,check,SITES,MODES

METHODS=('prior','plain','support','learned','recovery')


def version(mode):
    if mode=='external':
        return ext.version()|source('external.json after.py')
    return e.version(mode)|source('after.py recover.py RECOVERY.md results-'+mode+'.json')


def walks(mode):
    if mode=='external':
        for site in ext.site.SITES:
            for i in range(len(ext.site.codes(site,'validation'))):
                yield site,i,ext.load(site,i)
    else:
        files=e.g.ready(mode,'validation')
        raw=e.cache.ready(mode)
        for site in SITES:
            for i in range(e.g.c.infer.rec.N[site]):
                a=e.g.load('validation-'+mode,site,i,files)
                w=e.cache.load(site,i,mode,raw)
                np.testing.assert_array_equal(a['t'],w['t'])
                yield site,i,a|dict(peak=w['z'][:,0],power=w['q'][:,0],origin=w['origin'])
        check(raw==e.cache.ready(mode) and files==e.g.ready(mode,'validation'),'Changed input')


def predict(a,model,cut):
    data={k:a[k] for k in ('t','v','base','z','x','plain_x','plain_z','peak','power')}
    views,_=e.replay(data,model,cut)
    views['recovery']=recover.apply(data,data['peak'],data['power'])
    return {k:views[k] for k in METHODS}


def main(mode):
    external=mode=='external'
    check(external or mode in MODES,'Unknown mode')
    src=version(mode)
    model,cut=e.train.model('research' if external else mode)
    records=defaultdict(list)
    masks=defaultdict(list)
    stats=defaultdict(Counter)
    groups={}
    ids=[]
    checks=0
    for site,i,a in walks(mode):
        out=predict(a,model,cut)
        n=len(a['t'])//2
        prefix=predict({k:x[:n] for k,x in a.items() if k not in ('origin','gyro')},model,cut)
        for k,view in out.items():
            np.testing.assert_allclose(prefix[k],view[:n],rtol=0.,atol=1.e-7,equal_nan=True)
            stats[k].update(e.ev.motion(a['base'],view))
        checks+=1
        y=e.ev.truth(site,i)
        for k,view in out.items():
            records[k].append(e.ev.evaluate(a['t'],view,y,a['origin']))
        change=np.diff(y[:,3])!=0
        masks['change'].append(change)
        masks['negative'].append(y[1:,3]<0)
        for k,cond in [('single',not change.any()),('multi',change.any()),
                       *[(s,s==site) for s in (ext.site.SITES if external else SITES)]]:
            masks[k].append(np.full(len(change),cond))
        if external:
            masks['unrepeated_walk'].append(np.full(len(change),site!='CAR'))
            masks['no_gyro'].append(np.full(len(change),not bool(a['gyro'])))
        else:
            masks['hand_protocol'].append(np.full(len(change),site in ('2018','2019')))
        order=e.ev.points(y)
        ids.extend([groups.setdefault((site,min(order,order[::-1])),len(groups))]*len(change))
    values=e.compare(records,masks,ids)
    if external:
        ref=read('../route_transfer/combined')['modes']['external']
        check(values['prior']['scores']==ref['scores'] and (checks,len(groups),len(ids))==(9,5,607),
              'Additional sites changed')
    else:
        ref=read('results-'+mode)['values']
        check(all(values[k]==ref[k] for k in METHODS[:-1]) and (checks,len(groups),len(ids))==(63,25,691),
              'Development controls changed')
    check(src==version(mode),'Source changed')
    for k in METHODS:
        s=values[k]
        print(mode,k,s['scores']['pass5'],s['scores']['pass3'],s['paired']['5'],stats[k],flush=True)
    save('after-'+mode,dict(source=src,mode=mode,values=values,stats=stats,checks=checks,routes=len(groups)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
