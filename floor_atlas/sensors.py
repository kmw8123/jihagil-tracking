"""No pressure, network, marker times after departure or destination in inference."""
from collections import Counter
import json
import numpy as np
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits
from timing_guard import audit as au
from signal_match import train as raw
from stride_field import records as sr
from floorflow import v3
from tracking.train import xy
from . import check,read,save,stamp,LOCAL,HERE,SITES,digest


def version():
    return stamp('PLAN.md __init__.py sensors.py ../timing_guard/audit.py ../tracking/motion.py '
          '../tracking/attitude.py ../tracking/train.py ../signal_match/train.py ../stride_field/records.py '
          '../floorflow/v3.py ../floorflow/model.py ../floorflow/decision_v3.json ../floorflow/teacher_v3.json '
          '../floors/linear_2022.json ../floors/model.py ../models/ipin2025/speed.npz ../compass/features.py '
          '../vertical_stride/guard.py ../vertical_stride/model.py ../vertical_stride/stream.py '
          '../heading_drift/model.py ../step_vector/run.py')


def encode(data,t0,n,cfg):
    # Length is for scheduling only, keep predictions after last reading as in the control.
    body={k:data[k] for k in ('ACCE','GYRO')}
    body['PRES']=np.empty((0,2))
    body['clock']=np.array([[t0+.5*n+.001]])
    o=au.motion.encode(body,t0)
    t=o['t']
    check(len(t)==n and not np.any(o['X'][:,86:]) and np.isnan(o['p']).all(),'Pressure removal')
    turn=au.attitude.propagate(body,t0,t)
    a=data['AHRS']
    _,hd,conf=au.observe(a,dict(o,turn=turn))
    gyro=np.exp(1j*(np.cumsum(turn)-.5*turn))
    offset=lfilter([.018],[1.,-.982],hd*gyro.conj()*conf)
    d=dict(turn=turn,gyro=gyro,az=offset,old=au.motion.predict(o,au.speed()))
    direct=au.variants(o,d,a)[0]['direct']
    v=au.apply_guard(o,au.vector(direct),*cfg)
    config=v3.decision().copy()
    check(config.pop('tree_weight')==0.,'Tree weight')
    wt=config.pop('teacher_weight')
    p=(1.-wt)*v3.model.linear_prob(o)+wt*v3.teacher_prob(o)
    return dict(t=t,v=v,turn=o['turn'],prob=p,valid=o['valid'])


def source(job,manifest,cfg,cut):
    s,split,i=job
    check(s in SITES and ((split=='train' and i in range(raw.N[s])) or
        (split=='validation' and i in range(raw.VAL[s]))),'Restricted')
    survey=split=='train'
    filename=raw.source(job)
    record=sr.get(job,manifest)
    with np.load(filename,allow_pickle=False) as a:
        data={k:a[k] for k in ('ACCE','GYRO')}
        channel=a['PRES']
        if s=='2018':
            data['AHRS']=a['AHRS']
        else:
            with np.load(au.LOCAL/s/'ahrs'/filename.name,allow_pickle=False) as f:
                data['AHRS']=f['a']
        if survey:
            start=record['start']
            mark=a['POSI']
            np.testing.assert_array_equal(mark[0],start)
        else:
            with np.load(au.path(job),allow_pickle=False) as b:
                start=b['start']
                old=bool(b['pressure'])
    pressure=bool(np.isfinite(au.motion.median_pressure(channel,[start[0]])[0]))
    if not survey:
        check(pressure==old,'Missing start pressure')
    t=record['t']
    w=encode(data,start[0],len(t),cfg)
    np.testing.assert_allclose(w['t'],t,rtol=0.,atol=1.e-8)
    if cut:
        j=len(t)//2
        early=encode({k:v[v[:,0]<=t[j-1]] for k,v in data.items()},start[0],j,cfg)
        for k in early:
            np.testing.assert_allclose(early[k],w[k][:j],rtol=0.,atol=1.e-7)
    def position(y):
        coords=xy(y,record['origin'])
        return coords[:,0]+1j*coords[:,1]
    w.update(origin=record['origin'],pressure=np.array(pressure),begin=np.array(position(start[None])[0]),
             level=np.array(start[3]),mag=np.where(record['valid'][:,None],record['mag'],np.nan))
    if survey:
        w.update(z=position(mark),mark=mark)
    return w


def file(s,split,i):
    check(s in SITES and type(i)==int and ((split=='train' and i in range(raw.N[s])) or
          (split=='validation' and i in range(raw.VAL[s]))),'Forbidden data')
    return LOCAL/f'{s}-{split}-{i}.npz'


def load(s,split,index):
    check(split in ('train','validation') and s in SITES,'Split')
    result=[]
    for i in range((raw.N if split=='train' else raw.VAL)[s]):
        f=file(s,split,i)
        check(digest(f)==index[f.name],'Altered cache')
        with np.load(f,allow_pickle=False) as a:
            result.append(dict(a))
    return result


def ready():
    d=read('inputs')
    check(d['source']==version() and digest(LOCAL/'manifest.json')==d['index'],'Wrong features')
    return json.loads((LOCAL/'manifest.json').read_text('utf8'))


def main():
    check(not LOCAL.resolve().is_relative_to(HERE.parent),'External data only')
    LOCAL.mkdir(parents=True,exist_ok=True)
    src=version()
    cfg=au.load_config()
    manifest=sr.manifest()
    tally={}
    idx={}
    for split in ('train','validation'):
        count=Counter()
        for s in SITES:
            for i in range((raw.N if split=='train' else raw.VAL)[s]):
                w=source((s,split,i),manifest,cfg,i==0)
                f=file(s,split,i)
                if f.exists():
                    with np.load(f,allow_pickle=False) as a:
                        check(set(w)==set(a.files),'Changed fields')
                        for k in w:
                            np.testing.assert_array_equal(a[k],w[k])
                else:
                    np.savez(f,**w)
                idx[f.name]=digest(f)
                count.update(walks=1,ticks=len(w['t']),absent=int(not w['pressure']),cuts=int(i==0))
            print(s,split,dict(count),flush=True)
        tally[split]=count
    f=LOCAL/'manifest.json'
    if f.exists():
        check(idx==json.loads(f.read_text('utf8')),'Changed rows')
    else:
        f.write_text(json.dumps(idx,sort_keys=True),'utf8')
    check(src==version(),'Source changed')
    save('inputs',dict(source=src,index=digest(f),counts=tally))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
