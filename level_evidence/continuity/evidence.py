"""Floor-specific evidence at the current XY. No validation label or future packet is used."""
from functools import lru_cache
import numpy as np
from signal_path.prepare import jobs,cache,load,signals
from signal_path.survey import read,atlas_file
from stable_level.evidence import evidence_rows
from floors.model import smooth


@lru_cache(None)
def atlas(year):
    return load(atlas_file(year,-1))


def local_support(screen,pts,p,width=6.):
    xy=screen[:,0]+1j*screen[:,1]
    centers=pts[:,0]+1j*pts[:,1]
    distance=abs(xy[:,None]-centers)
    weight=p*np.exp(-.5*(distance/width)**2)
    z=np.stack([weight[:,pts[:,2]==k].sum(1) for k in range(3)],axis=1)
    return z/np.maximum(z.sum(1,keepdims=True),.04)


def similarity(screen,bank,obs):
    xy=screen[:,0]+1j*screen[:,1]
    pts=bank['pts']
    centers=pts[:,0]+1j*pts[:,1]
    sim=obs['wifi']@bank['wifi'].T
    wifi=np.zeros((len(screen),3))
    field=np.zeros_like(wifi)
    for k in range(3):
        m=pts[:,2]==k
        dist=abs(xy[:,None]-centers[m])
        cost=.15*np.minimum((dist/12.)**2,3.)
        score=sim[:,m]-cost
        wifi[:,k]=np.where(obs['radio'],score.max(1),0.)
        residual=abs(obs['field'][:,None,:]-bank['mag'][m])/(bank['dev'][m]+4.)
        mscore=np.exp(-.5*np.mean(residual**2,axis=2))-cost
        field[:,k]=np.where(obs['mag'],mscore.max(1),0.)
    return wifi,field


def observe(job,d,screen):
    if job not in jobs() or job[0]!='2022' or bool(d['pressure']):
        raise ValueError('Unsupported development record')
    raw=evidence_rows(job,d)
    pts=atlas(job[0])
    obs=read(job,d['t'],pts['keys'])
    wifi,mag=similarity(screen,pts,obs)
    local=local_support(screen,d['pts'],d['p'])
    np.testing.assert_array_equal(raw['level'],screen[:,2])
    return dict(raw,wifi=wifi,mag=mag,local=local)
