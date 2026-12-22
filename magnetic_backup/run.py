"""IPIN 2017 no-gyro development comparison. No evaluation split access."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from heldout_sources.ipin2017 import read_local
from tracking.filter import fixes
from recovery.refresh import deduplicate
from tracking.source import ROOT
from tracking.score import checksum
from tracking.train import xy
from paired.bridge import locate
from paired.compare import xy_options
from paired.score import tables,evaluate
from heading_drift.stable import stable
from heading_drift.run import verify
from transfer17.run import geometry,fallback
from accel_only.model import speed
from .sensors import observations,signals,posterior

HERE=Path(__file__).resolve().parent

def train(cache):
    X=[];Y=[];Z=[]
    for name,r in read_local('train','UJIUB'):
        y=r['POSI']
        acc=r['ACCE']
        t=np.arange(y[0,0],y[-1,0],.5)
        hd,c,x,x2,ok=observations(acc,*cache[name],t)
        j=np.clip(y[:,0].searchsorted(t),1,len(y)-1)
        j-=(abs(y[j-1,0]-t)<abs(y[j,0]-t)).astype(int)
        keep=(abs(y[j,0]-t)<=1.5)&ok
        X.append(x[keep]); Z.append(x2[keep]);Y.append(y[j[keep],3])
    labels=np.concatenate(Y)
    models=[]
    for rows in (X,Z):
        m=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=4,
                              random_state=3927,class_weight='balanced',n_jobs=1)
        m.fit(np.vstack(rows),labels)
        models.append(m)
    return models,dict(records=len(Y),observations=len(labels),levels=np.bincount(labels.astype(int)).tolist())

def predict(raw,signals,start,g,links,models):
    acc=raw['ACCE']
    t0=start[0]
    t=t0+np.arange(1,int((acc[-1,0]-t0)*2)+1)*.5
    hd,c,x,x2,ok=observations(acc,*signals,t)
    v,fresh=speed(acc,t)
    ref=complex(*xy(start[None],g['origin'])[0])
    gps=fixes({'GNSS':deduplicate(raw['GNSS'],t,t0)},t,t0,g['origin'])
    turn=np.angle(hd*np.conj(np.r_[hd[0],hd[:-1]]))
    valid=ok&fresh
    f=np.full(len(t),start[3])
    d=dict(t=t,ref=ref,old=np.where(valid,v,0.),gyro=hd,az=c.astype(complex),
           gps=gps,turn=turn,valid=valid,floor=f)
    out={'gps':fallback(raw,d,start)}
    fl={'start':f}
    for key,m,z in zip(('field','field_rss'),models,(x,x2),strict=True):
        if len(g['levels'])==1:
            fl[key]=f
        else:
            assert np.array_equal(m.classes_,g['levels'])
            p=m.predict_proba(z)
            p[~ok]=1./len(g['levels'])
            fl[key]=posterior(p,g['levels'],start[3])
    # No additional floor signal is used as a timestamp for a landing.
    # Run the horizontal filter once with the fixed starting level and also
    # re-run on each proposed floor, without inferred landing teleportation.
    for name,h in fl.items():
        q=locate(dict(d,floor=h),g,{},start[3],**xy_options())[0]
        q=stable(q,t,t0,ref,.5*d['old']*hd)
        out[name]=np.where(valid[:,None],q,out['gps'])
    return t,out

def signature():
    return {n:checksum(ROOT/n) for n in ('magnetic_backup/run.py','magnetic_backup/sensors.py',
        'magnetic_backup/PLAN.md','transfer17/run.py','heldout_sources/ipin2017.py',
        'accel_only/model.py','accel_only/weights.json','paired/bridge.py')}

def main():
    verify(HERE/'lock.json',signature())
    cache=dict(signals())
    models,stats=train(cache)
    print(stats,flush=True)
    rows=[]
    for site in ('CAR','UJIUB'):
        tr=[(r['POSI'],r['PRES']) for _,r in read_local('train',site)]
        g,links,_=geometry(tr)
        for name,r in read_local('validation',site):
            if name not in cache:continue
            assert not len(r['GYRO']) and not len(r['PRES']) and not len(r['AHRS'])
            y=r.pop('POSI')
            t,out=predict(r,cache[name],y[0].copy(),g,links,models)
            allrows=np.ones(len(y)-1,bool)
            masks={'all':allrows,site:allrows,name:allrows,'change':np.diff(y[:,3])!=0,
                   'later':y[1:,0]-y[0,0]>60}
            rows.append((masks,{k:evaluate(t,v,y,g['origin']) for k,v in out.items()}))
    assert len(rows)==3
    result={}
    for key in sorted(set().union(*(s for s,a in rows))):
        selected=[(s[key],a) for s,a in rows if key in s and s[key].any()]
        q={k:tables(np.vstack([r[k][s] for s,r in selected])) for k in rows[0][1]}
        print(key,[(k,v['pass5'],v['pass3'],v['floor_count'],v['missing']) for k,v in q.items()])
        result[key]=q
    base=json.loads((ROOT/'transfer17/validation.json').read_text())['results']
    assert result['all']['gps']==base['missing_gyro']['fallback']
    compare=('references','pass5','pass3','floor_count','wrong_xy_only','wrong_floor_only','wrong_both','missing')
    combined={k:{f:int(v[f]+base['gyro']['default'][f]) for f in compare} for k,v in result['all'].items()}
    assert all(q['references']==607 for q in combined.values())
    verify(HERE/'validation.json',dict(fitting=stats,missing_gyro=result,all_devices=combined))

if __name__=='__main__':main()
