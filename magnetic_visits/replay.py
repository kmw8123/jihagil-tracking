"""Read only the training surveys plus raw development motion and magnetic signals."""
from pathlib import Path
import numpy as np
import json
from threadpoolctl import threadpool_limits
from recorder_channels import replay as rec,evaluate as base
from signal_match import extract,baseline
from tracking.source import ROOT,sha
from turn_arrival.evaluate import measure
from paired.score import tables,evaluate
from visit_signal import train
from . import locate

HERE=Path(__file__).resolve().parent
OUT=train.p.ROOT/'magnetic-visits'
MODES=('rotation','both')


def version():
    return dict(previous=rec.signature(),model=train.version(),source={k:sha(ROOT/k) for k in
        ('magnetic_visits/locate.py','magnetic_visits/replay.py','magnetic_visits/PLAN.md',
         'visit_signal/predict.py','visit_signal/display.py','cross_support/control.py',
         'recorder_channels/metrics.json','signal_match/features.py','signal_match/baseline.py')})


def record(job,saved):
    year,part,i=job
    if part!='validation':
        raise ValueError('Only validation')
    path=rec.file(year,i)
    if sha(path)!=saved['files'][path.name]:
        raise ValueError('Stale baseline')
    with np.load(path,allow_pickle=False) as f:
        screens={k:f[k] for k in MODES}
        t=f['t']
        pressure=bool(f['pressure'])
    # Compare the previous cached IMU-only display against the raw channel replay.
    with np.load(baseline.path(job),allow_pickle=False) as prev:
        np.testing.assert_allclose(t,prev['t'],atol=1.e-7,rtol=0)
        np.testing.assert_allclose(screens['both'],prev['plain'],atol=1.e-6,rtol=0)
        v=prev['v']
    with np.load(rec.source(year,i),allow_pickle=False) as f:
        acc=f['ACCE']
    with np.load(extract.target(job),allow_pickle=False) as f:
        mag=f['MAGN']
    np.testing.assert_array_equal(screens['rotation'][:,2],screens['both'][:,2])
    return screens,t,v,acc,mag,pressure


def roll(t,v,screens,acc,mag,atlas,models):
    w=locate.signal(t,acc,mag)
    r=locate.positions(w,v,screens['both'][:,2],atlas,models)
    views={m:locate.compare(s,v,r) for m,s in screens.items()}
    return views,r,int(w['valid'].sum())


def prefix(t,v,screens,acc,mag,atlas,models,views,r):
    n=min(113,len(t)//2)
    short,a,_=roll(t[:n],v[:n],{k:x[:n] for k,x in screens.items()},
        acc[acc[:,0]<=t[n-1]],mag[mag[:,0]<=t[n-1]],atlas,models)
    for key,x in a.items():
        np.testing.assert_allclose(r[key][:n],x,rtol=0.,atol=1.e-6)
    for m,d in short.items():
        for k,x in d.items():
            np.testing.assert_allclose(x,views[m][k][:n],rtol=0.,atol=1.e-6)


def compute():
    src=version()
    saved=base.read_cache()
    files=train.p.ready()
    weights,models=train.trained()
    old=json.loads((rec.HERE/'metrics.json').read_text('utf8'))
    OUT.mkdir(parents=True,exist_ok=True)
    rows={m:{} for m in MODES}
    motion={m:{} for m in MODES}
    switches={m:{} for m in MODES}
    masks,ids,routes=[],{},[]
    counts=dict(walks=0,ticks=0,magnetic=0,checks=0)
    stored={}
    for year,n in rec.N.items():
        atlas=locate.survey(train.p.train(year,files))
        for i in range(n):
            job=year,'validation',i
            screens,t,v,acc,mag,pressure=record(job,saved)
            views,r,active=roll(t,v,screens,acc,mag,atlas,models)
            prefix(t,v,screens,acc,mag,atlas,models,views,r)
            counts['magnetic']+=active
            counts['walks']+=1
            counts['ticks']+=len(v)
            counts['checks']+=len(MODES)
            dest=OUT/f'{year}-{i}.npz'
            np.savez(dest,**r)
            stored[dest.name]=sha(dest)
            for m,a in views.items():
                for view in a.values():
                    if (not np.isfinite(view).all() or np.any(view[:,2]!=screens[m][:,2])
                        or np.max(np.linalg.norm(np.diff(view[:,:2],axis=0),axis=1))>1.50001):
                        raise ValueError('Display changed floor or speed')
                measure(dict(screen=screens[m],active=v),a,motion[m],switches[m])
            # Score after predictions for both arms have been frozen.
            with np.load(rec.source(year,i),allow_pickle=False) as f:
                y=f['POSI']
            points=base.points(y)
            code=year,min(points,points[::-1])
            routes.extend([ids.setdefault(code,len(ids))]*(len(points)-1))
            flag=lambda b:np.full(len(y)-1,b,dtype=bool)
            masks.append(dict(all=flag(True),hand_protocol=flag(year in ('2018','2019')),
                no_pressure=flag(not pressure),below_zero=y[1:,3]<0.,
                **{k:flag(year==k) for k in rec.N}))
            for m,a in views.items():
                for k,x in a.items():
                    rows[m].setdefault(k,[]).append(evaluate(t,x,y,rec.geo(year)[0]['origin']))
        print('finished',year,counts,flush=True)
    modes={}
    for m in MODES:
        data={k:np.vstack(v) for k,v in rows[m].items()}
        groups={}
        for sub in masks[0]:
            sel=np.concatenate([u[sub] for u in masks])
            groups[sub]={k:tables(v[sel]) for k,v in data.items()}
            if groups[sub]['baseline']!=old['groups'][sub][m]:
                raise ValueError('Input channel reference drift')
        pairs={k:base.paired(data['baseline'],a,np.array(routes)) for k,a in data.items()}
        for k,t in groups['all'].items():
            stat=motion[m][k]
            stat['ratio']=round(stat.pop('distance')/stat.pop('imu'),6)
            print(m,k,t['pass3'],t['pass5'],t['changes_joint'],pairs[k]['5']['gain'],pairs[k]['5']['loss'])
        modes[m]=dict(groups=groups,motion=motion[m],paired=pairs)
    if src!=version() or len(ids)!=25 or len(routes)!=691 or counts['ticks']!=56533:
        raise ValueError('Incomplete experiment')
    result=dict(source=src,weights=weights['weights'],counts=counts,modes=modes)
    train.dump(HERE/'metrics.json',result)
    train.dump(OUT/'outputs.json',dict(source=src,files=stored,weights=weights['weights']))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        compute()
