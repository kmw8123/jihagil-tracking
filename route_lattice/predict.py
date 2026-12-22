"""Frozen development candidates for raw, throttled and absent radio conditions."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from gap_control.prepare import jobs,cache,mask,target,file,events,encode,MODES
from corridor_bank.network import infer
from signal_match.train import observations
from .train import HERE,OUT,ROOT,load,save,verify,checksum,Atlas,atlas_file,context,extract,lock as trained
from .path import BEAMS


@lru_cache(None)
def weights(yr):
    return Atlas(load(atlas_file(yr,-1))),load(HERE/'model.npz')


def output(job,mode):
    if job not in jobs() or mode not in MODES or OUT.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('External development predictions only')
    return OUT/job[0]/f'validation-{job[2]:03}-{mode}.npz'


def samples(job,t,start,atlas,mode):
    if job not in jobs() or mode not in MODES:raise ValueError('Unexpected request')
    field,ok=observations(job,t)['field']
    if mode=='none':
        packet=np.zeros((len(t),len(atlas.data['keys'])),'f4')
    else:
        packed=load(file(job))
        if mode=='sparse':
            _,packed=mask(load(target(job)),packed,start,mode)
        packet=events(packed,t,atlas.data['keys'])
    return dict(packet=packet,field=field[:,:3].astype('f4'),mag=ok)


def propose(d,obs,atlas,net):
    wifi,ready=encode(obs['packet'])
    s=context(d['prior'],d['active'],d['pts'],d['p'],dict(obs,wifi=wifi,radio=ready),atlas)
    enabled=s['ok']&~d['take']
    index=np.flatnonzero(enabled)
    y=np.zeros((len(enabled),BEAMS),complex)
    w=np.zeros(y.shape,'f4')
    for j in range(0,len(index),96):
        i=index[j:j+96]
        z,valid,x=extract(s,atlas,i)
        y[i]=z
        w[i]=infer(x,valid,net)
    np.testing.assert_allclose(w.sum(1),enabled,rtol=0.,atol=1.e-5)
    return dict(z=y,w=w,ready=ready)


def one(job):
    atlas,net=weights(job[0])
    counts={}
    for mode in MODES:
        d=load(cache(job,mode))
        fields=samples(job,d['t'],d['start'][0],atlas,mode)
        q=propose(d,fields,atlas,net)
        if mode=='none' and q['ready'].any():raise ValueError('Leakage')
        save(output(job,mode),**q)
        counts[mode]=np.array([len(d['t']),int(q['ready'].sum()),int((q['w']>0.).sum()),
                               int(d['take'].sum())],int)
    return counts


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/predict.py','route_lattice/model.npz',
         'route_lattice/examples.json','route_lattice/training.json','route_lattice/train_lock.json',
         'gap_control/prepare.py','gap_control/online.json','signal_path/survey.py','radio_budget/run.py')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',trained())
    verify(HERE/'predict_lock.json',lock())
    totals={mode:np.zeros(4,int) for mode in MODES}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for idx,walk in enumerate(pool.map(one,jobs())):
            for mode in MODES:totals[mode]+=walk[mode]
            if idx%10==0:print(idx+1,flush=True)
    stats={k:dict(zip(('ticks','with_fingerprint','hypotheses','gyro'),map(int,v))) for k,v in totals.items()}
    print(stats,flush=True)
    verify(HERE/'prediction.json',stats)
