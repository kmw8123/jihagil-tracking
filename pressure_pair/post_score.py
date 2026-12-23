"""Hold all horizontal parameters fixed when changing the upstream storey filter."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from . import posterior as model,joint as j,evaluate as e,read,save,check,SITES,stamp

g=model.g
r=j.r


def version():
    return model.version()|j.version('full')|stamp('posterior.json post_score.py joint.json '
                                           'joint_score.py joint-full.json joint-original.json joint-masked.json')


def worker(job):
    site,files,previous,masked,manifests,base,sig=job
    with threadpool_limits(limits=1):
        net=r.s.r.load(site)
        grid,keys=r.g.survey(r.g.p.train(site,files),net,'research')
        atlas=r.s.Atlas(net)
        graph=r.predict.transition.Map(r.learn.load(site),net)
        results=defaultdict(list)
        motion=defaultdict(lambda:defaultdict(Counter))
        n=0
        for i in range(g.rec.N[site]):
            raw=g.r.load(site,i,sig)
            current=model.load(site,i,previous)
            imu=e.d.load(site,i,masked)
            old=e.d.prior.load('phone',site,i,base)
            papers={k:j.load(k,site,i,manifests[k]) for k in j.KINDS}
            if np.array_equal(current,papers['full']['prior']):
                next_view=papers['full']
            else:
                n+=1
                a=dict(t=raw['t'],base=current,v=raw['v'])
                job=(site,'validation',i)
                w=r.g.p.load(job,files)
                obs=j.live.inputs('full',w,job,keys,hashlib.sha256())
                p,fresh=r.predict.score_stream(obs,a,net,'research',keys)
                next_view=j.apply(a,p,fresh,atlas,grid,graph)
            np.testing.assert_array_equal(imu,papers['masked']['prior'])
            for key in ('prior','fusion','adaptive'):
                views=dict(masked=papers['full'][key],filtered=next_view[key],
                           inertial=papers['masked'][key],original=papers['original'][key])
                for kind,value in views.items():
                    if kind=='filtered':
                        np.testing.assert_array_equal(value[:,2],current[:,2])
                    e.ev.motion(value,value)
                    motion[key][kind].update(e.counts(value))
                results[key].append(e.row(site,i,raw['t'],old['origin'],raw['present'],views))
    print(site,n,flush=True)
    return dict(results),{k:dict(v) for k,v in motion.items()},n


def inputs():
    return (r.g.p.ready(),model.ready(),e.d.ready(),{k:j.ready(k) for k in j.KINDS},
            e.d.prior.ready('phone'),g.r.ready())


def main():
    src=version()
    sig=inputs()
    rows=defaultdict(list)
    total=Counter()
    movement=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for values,motion,n in pool.map(worker,[(site,*sig) for site in SITES]):
            total.update(walks=len(values['prior']),recomputed=n)
            for key,r0 in values.items():
                rows[key].extend(r0)
                for k,c in motion[key].items():
                    movement[key][k].update(c)
    check(total['walks']==63 and inputs()==sig and version()==src,'Changed trajectories or sources')
    out={}
    for method,records in rows.items():
        ref=read('comparison')['groups'] if method=='prior' else read('joint')['results'][method]
        part=e.subset(records)
        out[method]={}
        for k,v in part.items():
            control=ref[k]['scores']
            check(v['scores']['masked']==control['full'] and v['scores']['inertial']==control['masked']
                  and v['scores']['original']==control['original'],'Changed motion or radio control')
            out[method][k]=dict(first=v['scores']['masked'],filtered=v['scores']['filtered'],
                                paired=v['paired']['filtered'])
            if k in ('all','removed','absent'):
                print(method,k,[(u,z['floor_count'],z['change_floor'],z['pass3'],z['pass5'],z['changes_joint'])
                                for u,z in v['scores'].items()])
    print(movement['prior'],flush=True)
    save('stability',dict(source=src,total=total,motion=movement['prior'],results=out))


if __name__=='__main__':
    main()
