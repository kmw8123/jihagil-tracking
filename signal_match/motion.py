"""Generate causal inertial tracks for training the correction gate, never validation."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from heading_drift.train import geo,channels,encode,floor
from .baseline import atlas,variants,vector,locate,xy_options,fuse,infer,feats,weights,stable
from .train import LOCAL,source,N
from .extract import target,STORE,YEARS


def motion_file(yr,i):
    target((yr,'train',i))
    return STORE/yr/f'pretrain-{i:03}.npz'


def motion(job):
    yr,i = job
    dest = motion_file(*job)
    if dest.exists():return
    with np.load(source((yr,'train',i)),allow_pickle=False) as x:
        r = {k:x[k] for k in ('ACCE','GYRO','PRES','GNSS')}
        s = x['POSI'][0]
        if yr=='2018':a=x['AHRS']
    if yr=='2018':
        o=encode(r,s[0])
    else:
        def read(sub):
            with np.load(LOCAL/yr/sub/f'train-{i:03}.npz',allow_pickle=False) as z:return dict(z)
        o = read('features')
        a = read('ahrs')['a']
    g,links = geo(yr)
    d = channels(r,o,s,g,a)
    d['floor'] = floor(r,o,s,g,a)
    e = variants(o,d,a)[0]['direct']
    v = vector(e)
    field = atlas(yr)
    p,q = [locate(z,g,links,s[3],atlas=field,**xy_options())[0] for z in (d,e)]
    raw = fuse(p,q,infer(feats(p,q,d,e,g),weights()))
    pred = stable(raw,d['t'],s[0],d['ref'],v)
    tmp = dest.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f,t=d['t'],start=s,ref=d['ref'],origin=g['origin'],v=v,prior=pred)
    tmp.replace(dest)


if __name__=='__main__':
    jobs = [(yr,i) for yr in YEARS for i in range(N[yr])]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,_ in enumerate(pool.map(motion,jobs)):
            if i%40==0:print('training trajectories',i+1,flush=True)
