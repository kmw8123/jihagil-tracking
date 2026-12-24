"""One CPU, train only calibration and support cloud, development truth after freeze."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
from threadpoolctl import threadpool_limits
from attitude_gap.data import ROOT,jobs,paths,truth,digest
from attitude_gap.model import check
from tracking.train import xy
from .model import vector, Atlas, parameters, positions
from .diagnostic import match, fit_motion, evaluate, summary

HERE=Path(__file__).resolve().parent
SOURCES=('yaw_rebase/PLAN.md yaw_rebase/model.py yaw_rebase/diagnostic.py yaw_rebase/run.py '
         'attitude_gap/data.py attitude_gap/model.py attitude_gap/backup.py attitude_gap/supplement.json '
         'tracking/train.py tracking/attitude.py tracking/motion.py tracking/source.py '
         'models/ipin2025/speed.npz')


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {k:sha(ROOT/k) for k in SOURCES.split()}


def save(name,doc):
    p=HERE/name
    if p.exists():
        check(json.loads(p.read_text('utf8'))==doc,'Existing result mismatch')
    else:
        with p.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')


def empty(path,name):
    """Read only the array header. Orientation and magnetometer values stay masked."""
    with ZipFile(path) as archive,archive.open(name+'.npy') as buf:
        ver=np.lib.format.read_magic(buf)
        check(ver in ((1,0),(2,0)),'Unknown array format')
        read=(np.lib.format.read_array_header_1_0 if ver==(1,0) else np.lib.format.read_array_header_2_0)
        shape,_,dtype=read(buf)
    check(len(shape)==2 and np.issubdtype(dtype,np.number),'Sensor metadata')
    return shape[0]==0


def load(job,speed,h,control):
    f,a,m,prior=paths(job)
    missing=empty(f,'AHRS') if job[0]=='2018' else empty(a,'a')
    check(empty(m,'MAGN')==missing,'Unpaired sensor availability')
    with np.load(prior,allow_pickle=False) as r:
        t,s=r['t'],r['start']
    with np.load(f,allow_pickle=False) as r:
        raw={k:r[k] for k in ('ACCE','GYRO','PRES')}
    digest(h,t,s,missing,*raw.values())
    v=vector(t,s,raw,speed)
    if control:
        n=len(t)//2
        truncated={k:x[x[:,0]<=t[n-1]] for k,x in raw.items()}
        np.testing.assert_allclose(v[:n],vector(t[:n],s,truncated,speed),rtol=0.,atol=1.e-8)
    return t,s,v,missing


def prepare(speed,src):
    h=sha256()
    samples={}
    marks={}
    fit={}
    natural=set()
    for job in jobs('train'):
        year,_,i=job
        t,s,v,absent=load(job,speed,h,not i)
        if absent:
            natural.add(job)
        with np.load(paths(job)[0],allow_pickle=False) as f:
            y=f['POSI']
        np.testing.assert_array_equal(y[0],s)
        digest(h,y)
        z=xy(y,s[1:3])
        ix=match(t,y[:,0])
        q=z[1:,0]+1j*z[1:,1]
        _,fit[job],_=fit_motion(v,ix,q)
        marks[job]=y
        samples[job]=(s,v,ix,q)
        if not i:
            print('Training',year,flush=True)
    check(len(natural)==4 and len(samples)==311,'Training coverage')
    atlas=Atlas(marks)
    models=dict(all=parameters(fit,None),missing=parameters(fit,natural))
    check(src==sources(),'Code changed')
    save('training.json',dict(source=src,training_inputs=h.hexdigest(),models=models))
    rows=defaultdict(list)
    for job,(s,v,ix,q) in samples.items():
        fold=dict(all=parameters(fit,None,job),missing=parameters(fit,natural,job))
        off=atlas.offset(job,s,v)
        pos=positions(v,off,fold)
        rows['natural' if job in natural else 'masked'].append(evaluate(v,off,ix,q,pos))
    grouped={k:summary(r) for k,r in rows.items()}
    check(sum(g['marks'] for g in grouped.values())==4032 and
          sum(g['ticks'] for g in grouped.values())==139021,'Training timing')
    print('Train calibration',models,flush=True)
    return atlas,models,grouped


def freeze(speed,atlas,models):
    h=sha256()
    prediction=sha256()
    frozen={}
    for job in jobs('validation'):
        year,_,i=job
        t,s,v,absent=load(job,speed,h,not i)
        off=atlas.offset(job,s,v)
        pred=positions(v,off,models)
        for n in (min(55,len(t)),len(t)//2):
            prefix=atlas.offset(job,s,v[:n])
            np.testing.assert_array_equal(off[:n],prefix)
            for k,p in positions(v[:n],prefix,models).items():
                np.testing.assert_allclose(pred[k][:n],p,rtol=0.,atol=1.e-7)
        frozen[job]=(t,s,v,off,pred,absent)
        digest(prediction,t,v,off,*pred.values())
        if not i:
            print('Frozen',year,flush=True)
    check(len(frozen)==63 and sum(len(x[0]) for x in frozen.values())==56533,'Development timing')
    return frozen,h.hexdigest(),prediction.hexdigest()


def score(frozen):
    h=sha256()
    rows=defaultdict(list)
    for job,(t,s,v,off,pred,absent) in frozen.items():
        time,z=truth(job,s,h)
        row=evaluate(v,off,match(t,time),z[1:],pred)
        rows['natural' if absent else 'masked'].append(row)
    grouped={k:summary(r) for k,r in rows.items()}
    old=json.loads((ROOT/'attitude_gap/supplement.json').read_text('utf8'))
    check(h.hexdigest()==old['scoring_inputs'],'Different scoring inputs')
    for key,group in grouped.items():
        before=old['results']['natural' if key=='natural' else 'no_compass']
        for k in ('walks','ticks','marks'):
            check(group[k]==before[k],'Changed cohort')
        for k in ('pass3','pass5','cumulative_mean','cumulative_median',
                  'segment_mean','segment_median','segment3','segment5'):
            check(group['online']['forward'][k]==before['contour'][k] and
                  group['online']['relative'][k]==before['direct'][k],'Old baseline changed')
    return grouped,h.hexdigest()


def main():
    src=sources()
    with np.load(ROOT/'models/ipin2025/speed.npz',allow_pickle=False) as data:
        speed=dict(data)
    atlas,models,train=prepare(speed,src)
    trained=sha(HERE/'training.json')
    frozen,signals,out=freeze(speed,atlas,models)
    check(src==sources() and trained==sha(HERE/'training.json'),'Changed sources')
    manifest={**src,'yaw_rebase/training.json':trained}
    save('frozen.json',dict(source=manifest,development_sensors=signals,
         development_predictions=out,raw_prefix_checks=10,prediction_prefix_checks=2*len(frozen)))
    dev,labels=score(frozen)
    check(src==sources(),'Changed experiment')
    save('aggregate.json',dict(source={**manifest,'yaw_rebase/frozen.json':sha(HERE/'frozen.json')},
         training=train,development=dev,scoring_inputs=labels))
    for subset in (train,dev):
        for k,g in subset.items():
            print(k,g['walks'],g['marks'],{m:(r['pass5'],r['cumulative_rmse'])
                  for m,r in g['online'].items()},dict(g['ceiling']),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
