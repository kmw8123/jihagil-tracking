"""Compare only previously identified development partitions. All predictions precede scoring."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from tracking.source import ROOT
from heading_drift.compare import (fit,survey,validation_obs,load_geo,predict as radio_model,estimates,
        slots,record,inputs,data18,files,evaluate,group,verify,checksum,weights,adjust,confirm,SET)
from heading_drift.run import locate,xy_options
from heading_drift.model import variants
from heading_drift.arbiter import infer,feats,fuse
from heading_drift.stable import stable
from tracking.train import xy
from .model import predict,replace,HERE
from .train import signature

def tasks():
    classifier=fit()
    loc=survey(load_geo('2022'))
    out=[(('2018','validation',i),None) for i in range(15)]
    for job in slots('validation'):
        support=None
        if job[0]=='2022':
            obs=validation_obs(job[2])
            support=radio_model(classifier,obs,record(job)[2]['t']),estimates(loc,obs)
        out.append((job,support))
    assert len(out)==63
    return out

def vector(state):
    return .5*state['old']*state['gyro']*np.exp(1j*np.angle(state['az']))

def bridge(pair,g,links,s):
    a,b=pair
    first,second=[locate(q,g,links,s[3],**xy_options())[0] for q in pair]
    pred=infer(feats(first,second,a,b,g),weights())
    return fuse(first,second,pred)

def correct(path,d,o,g,support):
    p,obs=support
    q=path.copy()
    if not np.isfinite(o['p'][0]):
        levels=confirm(d['floor'],g['levels'],p,.70,32)
        keep=np.isfinite(q).all(axis=1)
        q[keep,2]=levels[keep]
    return adjust(q,d['t'],obs,*SET['regional'])

def steps(o,d,a):
    states=variants(o,d,a)[0]
    local=predict(o,d,a)
    for mode in ('base','speed','angle','both'):
        yield mode,[replace(states[k],local,mode) for k in ('base','direct')]

def paths(g,links,o,d,s,a,support,rawlevel):
    plain={};assisted={};vec={}
    for name,pair in steps(o,d,a):
        v=vector(pair[1])
        vec[name]=v
        path=bridge(pair,g,links,s)
        plain[name]=stable(path,d['t'],s[0],d['ref'],v)
        if support is not None:
            if not np.array_equal(rawlevel,d['floor']):
                path=bridge([dict(q,floor=rawlevel) for q in pair],g,links,s)
            assisted[name]=stable(correct(path,d,o,g,support),d['t'],s[0],d['ref'],v)
    return plain,(assisted if support is not None else plain),vec

def diagnostics(vec,t,y,g):
    u,v=xy(y,g['origin']).T
    z=np.diff(u+1j*v)
    keep=(abs(z)>=5)&(np.diff(y[:,3])==0)
    i=t.searchsorted(y[:,0],side='right')
    def metrics(x):
        dz=np.diff(np.cumsum(np.r_[0j,x])[i])
        a=abs(np.angle(dz*z.conj(),deg=True))
        a[abs(dz)<.001]=180.
        return np.c_[abs(dz-z),abs(abs(dz)-abs(z)),a,abs(dz)-abs(z)][keep]
    return {n:metrics(x) for n,x in vec.items()}

def labels(job):
    if job[1]!='validation':raise ValueError('validation only')
    return data18()[1][job[2]][1]['POSI'] if job[0]=='2018' else np.load(files(job)[1],allow_pickle=False)

def grade(job,g,o,d,s,plain,assisted,vec=None):
    y=labels(job)
    t=d['t']
    changed=np.diff(y[:,3])!=0
    late=y[1:,0]-s[0]>60
    masks={'all':np.ones(len(late),bool),'later':late,'change':changed,'first60':~late,
           'after_first':(np.cumsum(changed)>0)&~changed,
           'no_pressure':np.full(len(late),not np.isfinite(o['p'][0]))}
    def one(res):
        jump={k:int((np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)>3).sum()) for k,q in res.items()}
        score={k:evaluate(t,q,y,g['origin']) for k,q in res.items()}
        return score,jump
    return (job[0],masks,one(plain),one(assisted)),diagnostics(vec,t,y,g) if vec else {}

def one(task):
    job,support=task
    if job[1]!='validation':raise ValueError('validation only')
    g,links,o,d,s,a=inputs(job)
    rawlevel=record(job)[2]['floor'] if support is not None else None
    return grade(job,g,o,d,s,*paths(g,links,o,d,s,a,support,rawlevel))

def collect(rows):
    reference=json.loads((ROOT/'heading_drift/stable_validation.json').read_text())
    output={};diag={}
    for yr in reference:
        idx=3 if yr in ('assisted','radio2022') else 2
        subset=[r for r in rows if (r[0][0]!='2018' if yr in ('previous','assisted')
                else r[0][0]==('2022' if yr=='radio2022' else yr))]
        res=group([r for r,_ in subset],idx)
        if idx==2 and rows[0][-1]:
            diag[yr]={}
            for method in rows[0][-1]:
                arr=np.vstack([q[method] for _,q in subset])
                diag[yr][method]=dict(pairs=len(arr),mean_vector_error=round(float(arr[:,0].mean()),4),
                    mae_distance=round(float(arr[:,1].mean()),4),median_angle=round(float(np.median(arr[:,2])),3),
                    mean_signed_distance=round(float(arr[:,3].mean()),4))
        for key in reference[yr]:
            for k,v in reference[yr][key]['motion'].items():
                if not k.endswith(('_loss','_gain')):assert v==res[key]['base'][k],(yr,key,k,v,res[key]['base'][k])
        output[yr]=res
        print(yr,[(k,v['pass5'],v['pass3'],v['p90_m']) for k,v in res['all'].items()],flush=True)
    return output,diag

def lock():
    assert signature()==json.loads((HERE/'train_lock.json').read_text())
    return {n:checksum(ROOT/n) for n in ('step_vector/training.json','step_vector/weights.npz',
        'step_vector/train_lock.json','step_vector/run.py','heading_drift/stable_validation.json',
        'heading_drift/rank.npz','heading_drift/model.py','heading_drift/stable.py','paired/bridge.py',
        'paired/xy_radio.py','heading_drift/compare.py','heading_drift/run.py')}

if __name__=='__main__':
    verify(HERE/'lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,tasks())):
            rows.append(r)
            if i%15==0:print('Completed',i+1,flush=True)
    results,diag=collect(rows)
    verify(HERE/'validation.json',results)
    verify(HERE/'displacement.json',diag)
