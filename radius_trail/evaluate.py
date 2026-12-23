"""Grade only after display generation, including a no-correction smoothing control."""
import sys
from collections import Counter,defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import combined as c
from tracking.train import xy
from . import cache,train,display,source,MODES,SITES,read,save,check

ev=c.ev


def provenance(mode):
    return cache.signature(mode)|train.version(mode)|source(
        'evaluate.py display.py fit-'+mode+'.json cache-'+mode+'.json '
        '../route_transfer/evaluate.py ../recorder_channels/evaluate.py '
        '../tracking/train.py ../tracking/evaluate.py ../paired/score.py ../route_transfer/online.py')


def predict(a,models):
    views,rank,pool=display.rerank(a,models)
    n=len(a['t'])//2
    prefix={k:a[k][:n] for k in ('t','base','v','q','z')}
    early,decisions,partial=display.rerank(prefix,models)
    for key,x in views.items():
        np.testing.assert_allclose(x[:n],early[key],atol=1.e-7,rtol=0.)
    for key,x in rank.items():
        np.testing.assert_array_equal(x[:n],decisions[key])
    np.testing.assert_allclose(pool[:n],partial,rtol=0.,atol=1.e-7,equal_nan=True)
    return views,rank,pool


def opportunities(a,y,pool):
    # Diagnostic upper bounds conditional on true position. Never used by display.
    k=a['t'].searchsorted(y[1:,0],side='right')-1
    check(k.min()>=0 and np.max(y[1:,0]-a['t'][k])<=.501,'Marker alignment')
    u=xy(y[1:],a['origin'])
    target=u[:,0]+1j*u[:,1]
    good=a['base'][k,2]==y[1:,3]
    near=(abs(pool[k]-target[:,None])<=5.)&good[:,None]
    raw=((a['q'][k]>0.)&(abs(a['z'][k]-target[:,None])<=5.)).any(1)&good
    base=near[:,0]
    latest=near[:,1:9].any(1)
    transported=near[:,9:].any(1)
    any_new=near.any(1)
    flags=dict(wrong_floor=~good,base=base,raw_add=raw&~base,aligned_add=latest&~base,
               past_only=transported&~latest&~base,all_candidates=any_new,
               gained_over_raw=any_new&~base&~raw,lost_from_raw=raw&~any_new,
               missed=good&~any_new)
    return Counter({k:int(v.sum()) for k,v in flags.items()})


def compare(records,masks,routes):
    groups={k:np.concatenate(v) for k,v in masks.items()}
    data={k:np.vstack(v) for k,v in records.items()}
    route=np.array(routes)
    baseline=data['prior']
    result={}
    for name,matrix in data.items():
        subsets={}
        for k,mask in groups.items():
            old,new=ev.success(baseline[mask]),ev.success(matrix[mask])
            subsets[k]=dict(n=len(old),prior=int(old.sum()),hit=int(new.sum()),
                            gain=int((~old&new).sum()),loss=int((old&~new).sum()),
                            near=int(ev.success(matrix[mask],3.).sum()),
                            floor=int(matrix[mask,1].sum()))
        result[name]=dict(scores=ev.tables(matrix),subsets=subsets,
                          paired=ev.paired(baseline,matrix,route))
    contrasts={name:ev.paired(data[name],data['learned'],route)
               for name in ('smooth_only','support','direct')}
    return result,contrasts


def main(mode):
    check(mode in MODES,'Unknown mode')
    src=provenance(mode)
    files=cache.ready(mode)
    models=train.load(mode)
    records=defaultdict(list)
    masks=defaultdict(list)
    groups={}
    routes=[]
    stats=defaultdict(Counter)
    bounds=Counter()
    checks=0
    for site in SITES:
        for i in range(c.infer.rec.N[site]):
            a=cache.load(site,i,mode,files)
            views,rank,pool=predict({k:a[k] for k in ('t','base','v','q','z')},models)
            checks+=1
            for key,view in views.items():
                if key!='direct':
                    stats[key].update(ev.motion(views['prior'],view))
                if key in rank:
                    k=rank[key]
                    stats[key].update(kept=int((k==0).sum()),current=int(((k>0)&(k<=8)).sum()),
                                      past=int((k>8).sum()))
            y=ev.truth(site,i)
            bounds.update(opportunities(a,y,pool))
            for key,view in views.items():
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
    values,contrasts=compare(records,masks,routes)
    ref=read('../motion_radius/results-'+mode)
    check(values['prior']['scores']==ref['values']['prior']['scores'],'Prior changed')
    check(checks==63 and len(groups)==25 and len(routes)==691,'Changed coverage')
    check(provenance(mode)==src and files==cache.ready(mode),'Changed inputs')
    for m,r in values.items():
        print(mode,m,r['scores']['pass5'],r['scores']['pass3'],r['paired']['5'],flush=True)
    print(bounds,flush=True)
    save('results-'+mode,dict(source=src,checks=checks,routes=len(groups),mode=mode,
                             stats=stats,bounds=bounds,values=values,contrasts=contrasts))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
