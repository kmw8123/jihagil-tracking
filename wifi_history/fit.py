"""Train ablations only at the two sites with BLE. Keep numerical files off-tree."""
from pathlib import Path
import numpy as np
from signal_match.extract import target
from slot_signal.train import (train_fixes,aligned,motion_file,observations,causal,bins,DEPTH,
    ExtraTreesClassifier,pack,infer,path,file,load,OUT,ROOT,N,verify,checksum,catalogue,mix)
from slot_signal.orbit_fit import features as orbit_features
from .features import stripped,split_keys,paired_context,quality

HERE = Path(__file__).resolve().parent
CACHE = OUT.parent/'wifi_history01'
YEARS = ('2022','2025')
MODELS = ('anonymous','full','orbit','keep_id','keep_summary')


def external(yr,key):
    if yr not in YEARS or key not in (*MODELS,'keys'):
        raise ValueError('Invalid survey')
    if CACHE.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Cache must stay external')
    return CACHE/yr/(key+'.npz')


def store(yr,key,weights):
    dest = external(yr,key)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        old = load(dest)
        if set(old)!=set(weights):
            raise ValueError('Incorrect architecture')
        for k,v in weights.items():
            np.testing.assert_array_equal(v,old[k])
    else:
        np.savez_compressed(dest,**weights)
    return dest


def inputs(key,x,no,r,rw,ok,valid,ready,wready):
    if key=='anonymous':
        return no,valid,17113
    if key=='full':
        return mix(no,rw,'full'),wready & valid,71041
    if key=='orbit':
        return orbit_features(no,rw),wready & valid,61043
    if key=='keep_id':
        return mix(no,r,'full'),ready & ok,71041
    if key=='keep_summary':
        return mix(x,rw,'full'),wready & ok,71041
    raise ValueError('Unknown branch')


def summarize(rows):
    return {name:{k:int(v) for k,v in zip(('arrivals','known_fresh','selected',
                  'ticks_with_signal','ticks_selected'),sum(r[name] for r in rows))}
            for name in ('WIFI','BLE4')}


def prepare(yr):
    packets = [load(file((yr,'train',i))) for i in range(N[yr])]
    keys = load(catalogue(yr))['keys']
    wk = split_keys(packets,keys)
    store(yr,'keys',dict(keys=wk))
    blocks = []
    measurements = []
    for i,y in enumerate(train_fixes(yr)):
        job = yr,'train',i
        d = load(motion_file(yr,i))
        t = d['t']
        a = packets[i]
        obs = observations(job,t)
        x,ok = obs['combined']
        no,valid = stripped(obs)
        r,ready,rw,wready = paired_context(a,t,keys,wk)
        _,z,take,w,_,_ = aligned(d,y)
        base = take & ok
        if np.any(valid&~ok):
            raise ValueError('Unknown training row')
        _,counts = quality(t,a,load(target(job)),keys,wready)
        measurements.append(counts)
        matrices = (causal(x,d['v'],'combined'),causal(no,d['v'],'combined'),
                    r,rw,ok,valid,ready,wready)
        blocks.append(([m[base] for m in matrices],z[base],w[base],len(t)))
    w = np.concatenate([b[2] for b in blocks])
    centers,y = bins(np.vstack([b[1] for b in blocks]),w)
    np.testing.assert_array_equal(centers,load(path(yr,'align'))['points'])
    meta = dict(records=len(blocks),ticks=sum(b[3] for b in blocks),samples=len(y),
                classes=len(centers),wifi_slots=len(wk),ble_slots=len(keys)-len(wk),
                packets=summarize(measurements),models={})
    features = [np.concatenate(m,axis=0) for m in zip(*[b[0] for b in blocks])]
    return features,w,y,meta


def fit(yr):
    features,w,y,meta = prepare(yr)
    print(yr,'prepared',meta,flush=True)
    for key in MODELS:
        z,active,seed = inputs(key,*features)
        keep = np.ptp(z[active],axis=0) > 1.e-7
        u = z[active][:,keep].astype('f4')
        clf = ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=4,
                                   random_state=seed,n_jobs=1,class_weight='balanced')
        clf.fit(u,y[active],sample_weight=w[active])
        m = pack(clf)
        m['cls'] = clf.classes_[m['cls']].astype('i2')
        m['shape'][1] = meta['classes']
        m['keep'] = keep
        test = u[::max(1,len(u)//700)]
        np.testing.assert_allclose(infer(m,test)[:,clf.classes_],clf.predict_proba(test),
                                   rtol=0.,atol=1.e-10)
        dest = store(yr,key,m)
        meta['models'][key] = dict(digest=checksum(dest),samples=len(u),width=u.shape[1],
                                   classes=len(clf.classes_),bytes=dest.stat().st_size)
        print(yr,key,len(u),flush=True)
    return meta


def signature():
    return {n:checksum(ROOT/n) for n in ('wifi_history/features.py','wifi_history/fit.py',
          'slot_signal/features.py','slot_signal/extract.py','slot_signal/train.py',
          'slot_signal/orbit_fit.py','survey_align/fit.py','survey_align/training.json',
          'signal_match/tree.py','signal_match/features.py','slot_signal/training.json')}


if __name__=='__main__':
    verify(HERE/'training_lock.json',signature())
    verify(HERE/'training.json',{yr:fit(yr) for yr in YEARS})
