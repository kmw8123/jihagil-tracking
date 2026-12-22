"""Frozen, single-process diagnostic. Only train and validation caches may be opened."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIZES = {'2018':(22,15), '2019':(50,9), '2020':(78,13), '2022':(89,24), '2025':(72,2)}
BLOCKS = dict(
    clock=['acc_n','acc_age','gyro_n','gyro_age','mag_n','mag_age'],
    radio=['wifi_callback','wifi_2s','wifi_n','wifi_peak','ble_n','ble_peak'],
    imu=['acc_std','gyro_mean','gyro_std','speed','chord','motion_ratio'],
    evidence=['map_ready','map_similarity','posterior','class_jump','class_switch'])
BLOCKS['combined'] = BLOCKS['clock']+BLOCKS['radio']+BLOCKS['imu']+BLOCKS['evidence']


def read(rel):
    return json.loads((ROOT / rel).read_text('utf8'))


def keys(yr, part, j):
    if yr not in SIZES or part not in ('train','validation') or type(j) != int:
        raise ValueError('Development records only')
    if not 0 <= j < SIZES[yr][part == 'validation']:
        raise ValueError('Out of range')
    return yr, part, j


def pairs(t, marks):
    if (not np.allclose(np.diff(t),.5) or not np.all(np.diff(marks[:,0])>0)
            or not np.isfinite(marks[:,:4]).all()):
        raise ValueError('Bad clock')
    gap = np.diff(marks[:,0])
    end = marks[1:,0]
    index = t.searchsorted(np.column_stack([end-.5*gap, end]), side='right')-1
    if (index[:,1] < 0).any() or (end-t[index[:,1]]>.501).any():
        raise ValueError('Unmatched endpoint')
    # If the first gap is extremely short a middle tick might be unavailable.
    if (index[gap>=12,0]<0).any():raise ValueError('Missing middle')
    return index.clip(0),gap


def last_window(t, data, key):
    stamps = data[:,0]
    if (np.diff(stamps)<0).any():raise ValueError('Unordered arrival')
    a, b = (stamps.searchsorted(u, side='right') for u in (t-2., t))
    if key in ('wifi','ble'):
        last = t.searchsorted(stamps)
        ok = (last<len(t)) & (stamps>t[0]-2.)
        peak = np.full(len(t),-120.)
        np.maximum.at(peak,last[ok],data[ok,-1])
        best = np.maximum.reduce([peak[np.arange(len(t)).clip(k)-k] for k in range(4)])
        return ({'wifi_callback':(b>stamps.searchsorted(t-.5,side='right')).astype(float),
                 'wifi_2s':(b>a).astype(float),'wifi_n':b-a,'wifi_peak':best} if key=='wifi'
                 else {'ble_n':b-a,'ble_peak':best})
    age = (np.minimum(1.,t-stamps[(b-1).clip(0)]) if len(stamps) else np.ones(len(t)))
    out = {key+'_n':b-a, key+'_age':np.where(b,age,1.)*1000}
    if key in ('acc','gyro'):
        m = np.linalg.norm(data[:,-3:],axis=1)
        def avg(x):
            s = np.r_[0.,np.cumsum(x)]
            return (s[b]-s[a])/np.maximum(1,b-a)
        out[key+'_std'] = np.sqrt(np.maximum(0.,avg(m*m)-avg(m)**2))
        if key=='gyro':out[key+'_mean'] = avg(m)
    return out


def check_prefix(t, acc, aux, packets, atlas, v):
    from signal_match.features import build
    from walking_signal.fit import causal
    from slot_signal.features import events,context
    from signal_path.survey import encode
    k = len(t)//2
    cut = t[k-1]
    def calc(time, a, m, p):
        feats, ok = build(time,a,m)['combined']
        combined = causal(feats,v[:len(time)],'combined')
        e = events(p,time,atlas['keys'])
        f, mask = context(e)
        wi, valid = encode(e)
        return combined,ok,f,mask,wi,valid
    full = calc(t,acc,aux,packets)
    small = calc(t[:k],acc[acc[:,0]<=cut],
                 {h:q[q[:,0]<=cut] for h,q in aux.items()},
                 {h:q[packets['time']<=cut] for h,q in packets.items()})
    for a,b in zip(full,small,strict=True):
        np.testing.assert_allclose(a[:k],b,atol=1.e-6,rtol=0)
    return full[-2],full[-1],k


def shift(x, n):
    return x[(np.arange(len(x))-n).clip(0)]


def features(t, index, acc, gyro, aux, packets, atlas, v, pts, p, view):
    wi, ready, k = check_prefix(t,acc,aux,packets,atlas,v)
    values = {}
    for key,data in zip(('acc','gyro','mag','wifi','ble'),
                         (acc,gyro,aux['MAGN'],aux['WIFI'],aux['BLE4']),strict=True):
        values.update(last_window(t,data,key))
    z = np.cumsum(v)
    s = np.cumsum(abs(v))
    dist = np.maximum(0.,s-shift(s,4))
    chord = z-shift(z,4)
    top = p.argmax(1)
    loc = pts[top]
    jump = np.linalg.norm(loc[:,:2]-shift(loc,1)[:,:2],axis=1)
    switch = loc[:,2]!=shift(loc,1)[:,2]
    available = p.max(1)>0
    valid = available & shift(available,1)
    values.update(speed=dist/2.,chord=abs(chord),motion_ratio=abs(chord)/np.maximum(.01,dist),
                  posterior=p.max(1),class_jump=((jump>5.)&valid).astype(float),
                  class_switch=(switch&valid).astype(float),map_ready=ready.astype(float))
    if view is not None:
        path=view[:,0]+1j*view[:,1]
        walk=path-shift(path,4)
        values.update(display_speed=abs(walk)/2.,display_difference=abs(walk-chord),
                      display_difference_2m=(abs(walk-chord)>2.).astype(float),
                      display_switch=(view[:,2]!=shift(view[:,2],4)).astype(float))
    values = {a:b[index] for a,b in values.items()}
    values['map_similarity']=(wi[index.ravel()]@atlas['wifi'].T).max(1).reshape(index.shape)
    if any(not np.isfinite(x).all() for x in values.values()):raise ValueError('Nonfinite feature')
    return values,k


def one(job, atlas, fold, route):
    from signal_match.train import source
    from signal_match.extract import target
    from slot_signal.extract import file
    from corridor_bank.crossfit import motion_file, destination
    from signal_path.prepare import signals, cache, load
    from survey_align.fit import aligned
    from tracking.evaluate import evaluate
    yr,part,j = keys(*job)
    train = part=='train'
    with np.load(source(job),allow_pickle=False) as f:
        acc,gyro,y = f['ACCE'],f['GYRO'],f['POSI']
    if train:
        d=load(motion_file(yr,j))
        model=load(destination(yr,j))
        if model['s'].item()!=fold:raise ValueError('Out-of-fold mismatch')
        view=None
    else:
        model=d=signals(job)
        view=load(cache(job,'best'))['view']
    t=d['t']
    np.testing.assert_array_equal(d['start'],y[0])
    i, gap = pairs(t,y)
    vals, k = features(t,i,acc,gyro,load(target(job)),load(file(job)),atlas,
                       d['v'],model['pts'],model['p'],view)
    end=i[:,1]
    label=np.diff(y[:,3])
    if train:
        valid=np.isfinite(d['prior'][end]).all(1)&(d['prior'][end,2]==y[1:,3])
        use=aligned(d,y)[2]
        vals['weak_target']=use[i].astype(float)
        score=np.zeros(len(gap),int)
    else:
        ex=evaluate(t,view,y,d['origin'])
        if not np.isfinite(ex).all():raise ValueError('Missing display')
        score=(ex[:,0]>5.).astype(int)+2*(ex[:,1]!=1.)
        valid=np.ones(len(gap),bool)
    data=dict(gap=gap, same=label==0, valid=valid, status=score,
              route=np.full(len(gap),route), year=np.full(len(gap),yr),
              fold=np.full(len(gap),fold), internal=np.arange(len(gap))<len(gap)-1, **vals)
    return data, k, len(t)


def gather(part):
    from signal_path.survey import atlas_file
    from signal_path.prepare import load
    from signal_match.train import source
    from signal_match.score import undirected,seq
    from corridor_bank.crossfit import split_indices
    if part not in ('train','validation'):raise ValueError('Unexpected split')
    data=[]
    routes={}
    ticks=prefix=0
    for yr,(nt,nv) in SIZES.items():
        marks=[]
        for j in range(nt if part=='train' else nv):
            with np.load(source(keys(yr,part,j)),allow_pickle=False) as f:marks.append(f['POSI'])
        split=(list(split_indices(marks)) if part=='train' else [(-1,None,np.arange(nv))])
        seen=set()
        for fold,_,idx in split:
            atlas=load(atlas_file(yr,fold))
            for j in idx:
                if int(j) in seen:raise ValueError('Repeated walk')
                seen.add(int(j))
                rid=routes.setdefault((yr,undirected(seq(marks[j]))),len(routes))
                row,k,n=one(keys(yr,part,int(j)),atlas,fold,rid)
                data.append(row)
                prefix+=k
                ticks+=n
        if len(seen)!=len(marks):raise ValueError('Coverage')
        print(part,yr,len(seen),prefix,flush=True)
    merged={k:np.concatenate([d[k] for d in data]) for k in data[0]}
    return merged,dict(walks=len(data),routes=len(routes),ticks=ticks,prefix_ticks=prefix)
