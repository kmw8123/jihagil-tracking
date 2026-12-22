"""Retrieve 16 candidates from each trained survey using only sensor-derived motion and floor."""
import numpy as np
from threadpoolctl import threadpool_limits
from .collect import pm,prepared,local,manifest,OUT,HERE,hashfile,save,read,get
from .pattern import spatial,encode,pick,TOP,query
from .train import trained,signature as training,survey,ARMS


def path(job,arm):
    if job not in pm.jobs() or arm not in ARMS:
        raise ValueError('Only validation streams')
    return OUT/('match-%s-%s-%s.npz'%(job[0],job[2],arm))


def signature():
    return dict(train=training(),predict=hashfile(HERE/'predict.py'))


def estimate(r,bank,models,arm):
    n=len(r['ready'])
    out={k:np.zeros((n,TOP),'f4') for k in ('route','session')}
    z=np.zeros((n,TOP),complex)
    ix=np.flatnonzero(r['ready'])
    for start in range(0,len(ix),192):
        idx=ix[start:start+192]
        points,ok,x=query(pick(r,idx),bank,arm=='turn')
        z[idx]=points
        if ok.any():
            for key in out:
                value=np.zeros_like(points.real,'f4')
                value[ok]=models[key+'_'+arm].predict(x[ok]).clip(0.,1.)
                out[key][idx]=value
    return dict(out,z=z,level=r['floor'])


def matches():
    r=read('predictions')
    if (r['source']!=signature() or r['weights']!=trained()[0]['weights'] or
            len(r['files'])!=126 or r['ticks']!=56533):
        raise ValueError('Missing or stale matches')
    return r


def main():
    meta,models=trained()
    sig=manifest()
    obs=prepared()
    report=dict(source=signature(),weights=meta['weights'],files={},ticks=0)
    previous=None
    for i,job in enumerate(pm.jobs()):
        year=job[0]
        if year!=previous:
            bank=survey(year,meta)
            maps=dict(power=bank,turn=encode(bank))
            previous=year
        d=get(job,sig)
        with np.load(pm.cache(job,'none'),allow_pickle=False) as a:
            if a['radio'].any() or a['take'].any():
                raise ValueError('Radio entered inertial query')
            np.testing.assert_array_equal(d['t'],a['t'])
            x=spatial(a['active'],a['prior'][:,2],local(job,obs))
        for arm in ARMS:
            m=estimate(x if arm=='power' else encode(x),maps[arm],models,arm)
            f=path(job,arm)
            np.savez(f,**m)
            report['files'][f.name]=hashfile(f)
        report['ticks']+=len(d['t'])
        if i%10==9:
            print(i+1,report['ticks'],flush=True)
    if (report['ticks']!=56533 or len(report['files'])!=126 or signature()!=report['source']
            or meta!=trained()[0]):
        raise ValueError('Wrong model or population')
    save('predictions',report)
    print(report['ticks'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
