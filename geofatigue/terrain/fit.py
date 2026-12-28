"""Causal 12 s features. Weak terrain labels only, no coordinates or floor labels."""
from collections import Counter
from hashlib import sha256
import json,sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import sklearn
from . import fetch as f
from .. import manifest as m

HERE=Path(__file__).resolve().parent
LOCK=HERE/'lock.json'
MODES=('inertial','pressure','joint')
PARAMS=dict(n_estimators=128,max_depth=8,min_samples_leaf=8,max_features='sqrt',random_state=203,n_jobs=1)
LABELS=m.TERRAINS

def sha(b):return sha256(b).hexdigest()
def sources():
    names=['PLAN.md','fetch.py','fit.py','../manifest.py','../manifest.json']
    return {n:sha((HERE/n).read_text('utf8').encode()) for n in names}

def verify_lock():
    j=json.loads(LOCK.read_text('utf8'))
    m.check(j['source']==sources() and j['split']==f.KEY and j['params']==PARAMS,'Frozen experiment changed')
    return j

def features(t,x,p,until):
    lo,hi=np.searchsorted(t,[until-12,until],side='right')
    clock=t[lo:hi]-(until-12)
    a=x[lo:hi]
    baro=p[lo:hi]
    if len(clock)<240 or np.max(np.diff(np.r_[0,clock,12]))>.2+1e-8:
        return None,None
    imu=pressure=None
    if np.isfinite(a).all():
        idx=np.searchsorted(clock,np.arange(1,481)/40,side='right')-1
        y=a[np.maximum(0,idx)]
        spread=np.quantile(y,[.05,.25,.5,.75,.95],axis=0)
        z=y-np.mean(y,axis=0)
        energy=np.sum(z*z,axis=0)+1e-10
        spec=abs(np.fft.rfft(z*np.hanning(480)[:,None],axis=0))**2
        bands=[spec[k:j].sum(axis=0)/(1e-10+spec.sum(axis=0)) for k,j in [(1,10),(10,18),(18,36),(36,84)]]
        ac=[np.sum(z[:-k]*z[k:],axis=0)/energy for k in (10,20,30,40)]
        imu=np.concatenate([spread[2],spread[4]-spread[0],spread[3]-spread[1],np.std(y,axis=0),
                            np.mean(abs(np.diff(y,axis=0)),axis=0),*bands,*ac])
    if np.isfinite(baro).all() and np.all(baro>0):
        bounds=np.searchsorted(clock,np.arange(13),side='right')
        if np.all(np.diff(bounds)>0):
            h=np.array([np.median(baro[i:j]) for i,j in zip(bounds[:-1],bounds[1:])])
            h=1e6*np.log(h[0]/h)
            d=np.diff(h)
            trend=np.polyfit(np.arange(12),h,1)
            residual=h-np.polyval(trend,np.arange(12))
            pressure=np.r_[np.ptp(h),np.std(h),abs(trend[0]),np.std(residual),
                           abs(h[-1]),abs(d).mean(),np.std(d),np.max(abs(d)),
                           np.mean(abs(h[3:]-h[:-3])),np.mean(abs(h[5:]-h[:-5]))]
    return imu,pressure

def dataset(split):
    m.check(split in ('train','validation'),'No test access')
    if split=='validation':verify_lock()
    files=[r for r in f.inventory() if m.split_for(r.person)==split]
    m.check(len(files)==(78 if split=='train' else 23),'Incomplete manifest')
    out=[];hashes=[]
    for item in files:
        f.allow(item,split)
        path=f.CACHE/(str(item.file_id)+'.npz')
        with np.load(path,allow_pickle=False) as data:
            m.check(data['group'].item()==f.KEY and data['split'].item()==split,'Split drift')
            t,x,p=data['t'],data['x'],data['p']
            hashes.append([data['digest'].item(),sha(t.tobytes()+x.tobytes()+p.tobytes())])
        m.check(x.shape==(len(t),3) and p.shape==t.shape and t[0]==0 and np.all(np.diff(t)>=0),'Invalid sequence')
        for end in range(27,int(t[-1])+1,3):
            out.append((item.person,LABELS.index(item.terrain),*features(t,x,p,end)))
    info={'input_sha256':m.digest(hashes),'files':len(files),'windows':len(out),
          'people':len(set(x[0] for x in out)),'imu':sum(x[2] is not None for x in out),
          'pressure':sum(x[3] is not None for x in out)}
    return out,info

def vector(q,mode):
    i,p=q[2:]
    if mode=='joint':return np.r_[i,p] if i is not None and p is not None else None
    return i if mode=='inertial' else p

def balance(rows):
    n=Counter((r[0],r[1]) for r in rows)
    g=Counter(y for person,y in n)
    return np.array([len(rows)/(len(g)*g[r[1]]*n[r[0],r[1]]) for r in rows])

def train():
    records,counts=dataset('train')
    models={};summary={}
    for mode in MODES:
        rows=[r for r in records if vector(r,mode) is not None]
        model=ExtraTreesClassifier(**PARAMS)
        model.fit(np.stack([vector(r,mode) for r in rows]),[r[1] for r in rows],sample_weight=balance(rows))
        m.check(np.array_equal(model.classes_,np.arange(3)),'Label drift')
        modelbytes=sha256()
        for est in model.estimators_:
            tr=est.tree_
            for ar in (tr.feature,tr.threshold,tr.children_left,tr.children_right,tr.value):
                modelbytes.update(ar.tobytes())
        models[mode]=model
        summary[mode]=dict(count=len(rows),width=int(model.n_features_in_),model=modelbytes.hexdigest())
    return models,dict(params=PARAMS,source=sources(),split=f.KEY,models=summary,sklearn=sklearn.__version__,
                     numpy=np.__version__,train=counts,held_out_opened=False,field_verified=False)

def predict(rows,models,mode):
    pred=np.full(len(rows),3,int)
    for role in ([mode,'inertial'] if mode=='joint' else [mode]):
        idx=[i for i,r in enumerate(rows) if pred[i]==3 and vector(r,role) is not None]
        if idx:pred[idx]=models[role].predict(np.stack([vector(rows[i],role) for i in idx]))
    return pred

def metric(rows,pred):
    table=np.zeros((3,4),int);by={}
    for r,v in zip(rows,pred,strict=True):
        person,y=r[:2]
        table[y,v]+=1
        by.setdefault((person,y),[]).append(int(y==v))
    per=[float(np.mean([np.mean(a) for (_,k),a in by.items() if k==y])) for y in range(3)]
    return dict(confusion=table.tolist(),covered_people=[sum(int(k==y) for _,k in by) for y in range(3)],
                hits=int(np.trace(table)),missing=int(table[:,3].sum()),by_class=per,balanced=float(np.mean(per)))

def save(name,obj,first):
    out=HERE/name
    if first:
        with out.open('x',encoding='utf8',newline='\n') as stream:
            json.dump(obj,stream,allow_nan=False,indent=2)
            stream.write('\n')
    else:m.check(obj==json.loads(out.read_text('utf8')),'Reproduction mismatch')
    print(obj)

if __name__=='__main__':
    stage=sys.argv[1]
    m.check(stage in ('train','validation'),'No test mode')
    models,lock=train()
    if stage=='train':save('lock.json',lock,'--save' in sys.argv)
    else:
        m.check(lock==verify_lock(),'Training lock mismatch')
        validation,counts=dataset('validation')
        result={k:metric(validation,predict(validation,models,k)) for k in MODES}
        save('validation.json',dict(samples=counts,scores=result,scope='task terrain only',labels=list(LABELS),
             training_sha256=m.digest(lock),held_out_opened=False,field_verified=False),'--save' in sys.argv)
