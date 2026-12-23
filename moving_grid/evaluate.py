"""Measure only the last available screen at each post-launch survey label."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from radius_trail import cache
from radius_trail.evaluate import ev
from . import train,generate as g,decision as d,MODES,SITES,read,save,source,check

VIEWS=('prior','plain','support','learned','raw','raw_plain')


def version(mode):
    return train.version(mode)|g.version(mode,'validation')|source(
        'evaluate.py fit-'+mode+'.json validation-'+mode+'.json ../radius_trail/evaluate.py '
        '../radius_trail/results-'+mode+'.json ../radius_trail/follow-'+mode+'.json '
        '../route_transfer/online.py ../paired/score.py ../tracking/evaluate.py ../recorder_channels/evaluate.py')


def replay(a,model,cut):
    score=model.predict(d.features(a))
    v={'prior':a['base']}
    requests={'learned':d.request(a['x'],score,cut),'plain':d.deterministic(a['plain_x']),
              'support':d.deterministic(a['x'])}
    for k,fraction in requests.items():
        v[k]=d.screen(a,fraction,'plain_z' if k=='plain' else 'z')
    for name,key in [('raw','z'),('raw_plain','plain_z')]:
        y=a['base'].copy()
        y[:,0]=a[key].real
        y[:,1]=a[key].imag
        v[name]=y
    return v,requests


def compare(records,masks,groups):
    data={k:np.vstack(v) for k,v in records.items()}
    base=data['prior']
    result={}
    for k,m in data.items():
        sub={}
        for name,parts in masks.items():
            mask=np.concatenate(parts)
            old=ev.success(base[mask])
            hit=ev.success(m[mask])
            sub[name]=dict(n=len(hit),hit=int(hit.sum()),near=int(ev.success(m[mask],3.).sum()),
                           floor=int(m[mask,1].sum()),gain=int((~old&hit).sum()),loss=int((old&~hit).sum()))
        result[k]=dict(scores=ev.tables(m),subsets=sub,paired=ev.paired(base,m,np.array(groups)))
    return result


def main(mode):
    check(mode in MODES,'Unknown mode')
    src=version(mode)
    model,cut=train.model(mode)
    files=g.ready(mode,'validation')
    cache_files=cache.ready(mode)
    results=defaultdict(list)
    masks=defaultdict(list)
    stats=defaultdict(Counter)
    groups={}
    ids=[]
    checks=0
    diag=Counter()
    for site in SITES:
        for i in range(g.c.infer.rec.N[site]):
            a=g.load('validation-'+mode,site,i,files)
            original=cache.load(site,i,mode,cache_files)
            for tag in ('base','v','t'):
                np.testing.assert_array_equal(a[tag],original[tag])
            out,requests=replay(a,model,cut)
            n=len(a['t'])//2
            short,f=replay({k:w[:n] for k,w in a.items()},model,cut)
            for k,view in out.items():
                np.testing.assert_allclose(view[:n],short[k],rtol=0.,atol=1.e-7)
                if not k.startswith('raw'):
                    stats[k].update(ev.motion(a['base'],view))
                if k in requests:
                    np.testing.assert_allclose(requests[k][:n],f[k],rtol=0.,atol=1.e-8)
                    stats[k].update(requests=int((requests[k]>0).sum()))
            checks+=1
            y=ev.truth(site,i)
            for k,x in out.items():
                results[k].append(ev.evaluate(a['t'],x,y,original['origin']))
            change=np.diff(y[:,3])!=0
            for k,cond in [('single',not change.any()),('multi',change.any()),
                          ('hand_protocol',site in ('2018','2019')),*[(s,s==site) for s in SITES]]:
                masks[k].append(np.full(len(change),cond))
            masks['change'].append(change)
            masks['negative'].append(y[1:,3]<0)
            order=ev.points(y)
            ids.extend([groups.setdefault((site,min(order,order[::-1])),len(groups))]*len(change))
            j=a['t'].searchsorted(y[1:,0],side='right')-1
            current=a['base'][j,2]==y[1:,3]
            free=a['f'][j]==y[1:,3]
            diag.update(free_floor=int(free.sum()),floor_gain=int((free&~current).sum()),
                        floor_loss=int((current&~free).sum()),
                        plain_free_floor=int((a['plain_f'][j]==y[1:,3]).sum()))
        print(mode,site,checks,flush=True)
    values=compare(results,masks,ids)
    reference=read('../radius_trail/results-'+mode)
    check(values['prior']['scores']==reference['values']['prior']['scores'] and checks==63 and
          len(groups)==25 and len(ids)==691,'Reference or coverage changed')
    check(src==version(mode) and cache_files==cache.ready(mode) and
          files==g.ready(mode,'validation'),'Input changed')
    for k in VIEWS:
        r=values[k]
        print(mode,k,r['scores']['pass5'],r['scores']['pass3'],r['paired']['5'],stats.get(k),flush=True)
    print(mode,diag,flush=True)
    save('results-'+mode,dict(source=src,checks=checks,mode=mode,routes=len(groups),
              cut=cut,values=values,stats=stats,diagnostics=diag))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
