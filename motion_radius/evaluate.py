"""Compare frozen sensor proposals with the established display on actual markers."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import combined as c
from uah_trial.verify import check
from . import learn,predict,MODES,SITES,VIEWS,read,save,source

ev=c.ev


def provenance(mode):
    return learn.provenance()|source('evaluate.py predict.py fit-'+mode+'.json '
              '../route_transfer/combined.py ../route_transfer/combined.json '
              '../route_transfer/online_check.py ../route_transfer/online.py '
              '../route_transfer/evaluate.py ../route_transfer/handoff.py '
              '../tracking/evaluate.py ../paired/score.py ../recorder_channels/evaluate.py')


def replay(mode,site,i,files,prepared,net,keys,bank):
    a=c.infer.get(site,i,mode,files)
    job=site,'validation',i
    w=c.p.load(job,prepared)
    check('z' not in w and 'mark' not in w and 'POSI' not in w,'Unexpected reference data')
    np.testing.assert_array_equal(w['t'],a['t'])
    if mode=='phone':
        w={k:w[k] for k in ('t','mag','valid')}
    enabled=False
    if bank is not None:
        with np.load(c.p.pm.cache(job,'full'),allow_pickle=False) as f:
            enabled=not bool(f['pressure']) and len(np.unique(bank['floor']))>1
    base=c.project(w,a,mode,keys,bank,enabled)
    check(np.isfinite(base).all(),'Offline prior not available')
    views,updates=predict.infer(net,mode,w,base,a['v'],keys)
    n=len(base)//2
    prefix=({k:v[:n] for k,v in w.items()} if mode=='phone' else c.infer.truncate(w,n))
    small,_=predict.infer(net,mode,prefix,base[:n],a['v'][:n],keys)
    for k in views:
        np.testing.assert_allclose(views[k][:n],small[k],atol=1.e-4,rtol=0.,equal_nan=True)
    return a,views,updates


def compare(records,masks,routes):
    groups={k:np.concatenate(v) for k,v in masks.items()}
    baseline=np.vstack(records['prior'])
    result={}
    for name in VIEWS:
        matrix=np.vstack(records[name])
        subsets={}
        for k,mask in groups.items():
            old,new=ev.success(baseline[mask]),ev.success(matrix[mask])
            subsets[k]=dict(n=len(old),prior=int(old.sum()),hit=int(new.sum()),
                         gain=int((~old&new).sum()),loss=int((old&~new).sum()),
                         near=int(ev.success(matrix[mask],3.).sum()))
        result[name]=dict(scores=ev.tables(matrix),subsets=subsets,
                         paired=ev.paired(baseline,matrix,np.array(routes)))
    return result


def main(mode):
    check(mode in MODES,'Unknown mode')
    src=provenance(mode)
    files=c.infer.frozen()
    prepared=c.p.ready()
    ref=read('../route_transfer/combined')
    check(c.version()==ref['source'],'Frozen prior changed')
    records=defaultdict(list)
    masks=defaultdict(list)
    groups={}
    routes=[]
    stats=defaultdict(Counter)
    checks=0
    for site in SITES:
        net=learn.load(site,mode)
        if mode=='research':
            rows=c.p.train(site,prepared)
            keys=c.levels.h.channels(rows)
            bank=c.levels.h.join([c.levels.h.marker(w,keys) for w in rows])
        else:
            keys=bank=None
        for i in range(c.infer.rec.N[site]):
            a,views,updates=replay(mode,site,i,files,prepared,net,keys,bank)
            checks+=1
            y=ev.truth(site,i)
            for key,view in views.items():
                if key!='raw':
                    stats[key].update(ev.motion(views['prior'],view))
                    stats[key].update(updates=updates.get(key,0))
                records[key].append(ev.evaluate(a['t'],view,y,a['origin']))
            same=np.diff(y[:,3])==0
            masks['multi'].append(np.full(len(same),not same.all()))
            masks['single'].append(np.full(len(same),same.all()))
            masks['change'].append(~same)
            masks['hand_protocol'].append(np.full(len(same),site in ('2018','2019')))
            masks['negative'].append(y[1:,3]<0)
            for label in SITES:
                masks[label].append(np.full(len(same),label==site))
            order=ev.points(y)
            routes.extend([groups.setdefault((site,min(order,order[::-1])),len(groups))]*len(same))
        print(mode,site,checks,flush=True)
    values=compare(records,masks,routes)
    check(values['prior']['scores']==ref['modes'][mode]['scores'],'Prior changed')
    check(checks==63 and len(groups)==25 and len(routes)==691,'Changed coverage')
    check(provenance(mode)==src and files==c.infer.frozen() and prepared==c.p.ready(),'Changed inputs')
    for m,t in values.items():
        print(mode,m,t['scores']['pass5'],t['scores']['pass3'],t['paired']['5'],flush=True)
    save('results-'+mode,dict(source=src,checks=checks,routes=len(groups),stats=stats,values=values))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
