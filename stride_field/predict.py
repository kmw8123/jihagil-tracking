"""Match training signatures to every development frame without any radio inputs."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_limits
from .records import OUT,pm,get,manifest,hashfile
from .signature import profile,pick,query,TOP
from .train import reference_path,trained,SPLITS


@lru_cache(maxsize=1)
def survey(year,expected):
    f=reference_path(year)
    if hashfile(f)!=expected:
        raise ValueError('Map changed')
    return pm.load(f)


def path(job):
    if job not in pm.jobs():
        raise ValueError('Development set only')
    return OUT/f'match-{job[0]}-{job[2]}.npz'


def estimate(inputs,bank,models):
    out={k:np.zeros((len(inputs['ready']),TOP),'f4') for k in (*SPLITS,'fixed')}
    z=np.zeros_like(out['session'],dtype=complex)
    ix=np.flatnonzero(inputs['ready'])
    for i in range(0,len(ix),192):
        r=ix[i:i+192]
        points,ok,x=query(pick(inputs,r),bank)
        z[r]=points
        if not ok.any():
            continue
        # Non-learned control. The three cosine terms have weights 1, .88², .74².
        penalty=np.maximum(0.,1.+.88**2+.74**2-x[:,:,0])
        out['fixed'][r]=np.where(ok,np.exp(-4.*penalty),0.)
        for key in SPLITS:
            value=np.zeros_like(points.real,'f4')
            value[ok]=models[key].predict(x[ok]).clip(0.,1.)
            out[key][r]=value
    return dict(out,z=z)


def main():
    fit,models=trained()
    sig=manifest()
    report={'model':fit['model'],'source':hashfile(Path(__file__)),'files':{}}
    for j,job in enumerate(pm.jobs()):
        d=get(job,sig)
        # Read only inertial drift-corrected motion and pre-display floor of the masked arm.
        with np.load(pm.cache(job,'none'),allow_pickle=False) as a:
            v=a['active']
            level=a['prior'][:,2]
            if a['radio'].any() or a['take'].any():
                raise ValueError('Unexpected radio mode')
            np.testing.assert_array_equal(a['t'],d['t'])
        bank=survey(job[0],fit['sites'][job[0]]['sha256'])
        x=profile(v,level,d['mag'],d['valid'])
        out=estimate(x,bank,models)
        f=path(job)
        np.savez(f,**out,v=v,level=level)
        report['files'][f.name]=hashfile(f)
        if (j+1)%10==0:
            print('matched',j+1,flush=True)
    if report['source']!=hashfile(Path(__file__)) or report['model']!=trained()[0]['model']:
        raise ValueError('Model changed')
    (OUT/'predictions.json').write_text(json.dumps(report,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
