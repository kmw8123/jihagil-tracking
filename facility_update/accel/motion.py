"""Train a motion-only direction detector. Pressure labels exist on train only."""
import hashlib
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import sklearn
from unseen_site import source as src
from tracking import motion

HERE=Path(__file__).parent
CONFIG={'hold':(1.,0),**{f'{k}-{n}':(k,n) for n in (4,8,12) for k in (.12,.22,.32)}}
def digest(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def hashes(*names):
    return {k:hashlib.sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in names}

def features(acc,start):
    # No actual gyro, even for the validity mask. Project using gravity.
    fake=np.zeros_like(acc)
    fake[:,0]=acc[:,0]
    z=motion.encode(dict(ACCE=acc,GYRO=fake,PRES=np.empty((0,2))),start)
    cols=[i+j for i in (0,43) for j in [0,1,2,7,8,9,14,15,16,21,22,23,*range(28,43)]]
    x=z['X'][:,cols]
    valid=z['valid']&np.isfinite(x).all(1)
    x[~valid]=0
    return z['t'],np.hstack([x,src.smooth(x,.25)]).astype('f'),valid

def targets(p):
    # t-2 ... t+1 on trailing medians. Last two observations unlabelled.
    d=np.full(len(p),np.nan)
    d[4:-2]=(-8434.5/3)*np.log(p[6:]/p[:-6])
    valid=(np.abs(d)<=.05)|((np.abs(d)>=.12)&(np.abs(d)<=1.5))
    y=np.where(d>=.12,1,np.where(d<=-.12,-1,0))
    return valid,y

def train():
    rows=[]
    for site,f in src.files(src.TRAIN):
        with np.load(f,allow_pickle=False) as w:
            if not len(w['PRES']):continue
            t,x,ok=features(w['ACCE'],w['POSI'][0,0])
            good,y=targets(motion.median_pressure(w['PRES'],t))
        m=good&ok
        if m.any():rows.append((site,x[m],y[m]))
    X=np.vstack([r[1] for r in rows])
    Y=np.concatenate([r[2] for r in rows])
    sites=np.concatenate([np.full(len(y),s) for s,_,y in rows])
    weight=np.zeros(len(Y));counts={}
    for s in src.TRAIN:
        counts[s]={}
        for c in (-1,0,1):
            m=(sites==s)&(Y==c)
            src.check(m.sum()>0,'Missing pressure group')
            counts[s][str(c)]=int(m.sum())
            weight[m]=len(Y)/(9*m.sum())
    model=ExtraTreesClassifier(n_estimators=96,max_depth=12,min_samples_leaf=12,
                               random_state=812319,n_jobs=1)
    model.fit(X,Y,sample_weight=weight)
    src.check(list(model.classes_)==[-1,0,1],'Class order')
    return model,dict(support=counts,recordings=len(rows),train_hash=digest(X,Y,weight),
                      model_hash=digest(*[q for m in model.estimators_ for q in
                      (m.tree_.feature,m.tree_.threshold,m.tree_.value,m.tree_.children_left,m.tree_.children_right)]))

def detect(z,valid,cfg):
    threshold,ticks=CONFIG[cfg]
    e=np.zeros(len(z),dtype='i')
    if not ticks:return e
    n=sign=rest=0
    lock=False
    for i,(score,ok) in enumerate(zip(z,valid)):
        if not ok:
            n=sign=rest=0
            continue
        if lock:
            rest=rest+1 if abs(score)<.08 else 0
            if rest>=3:lock=False
            continue
        a=1 if score>=threshold else -1 if score<=-threshold else 0
        n=n+1 if a and a==sign else int(a!=0)
        sign=a
        if n>=ticks:
            e[i]=sign
            lock=True
            n=sign=rest=0
    return e

def input_only(model,a,start):
    t,x,ok=features(a,start)
    p=model.predict_proba(x)
    z=p[:,2]-p[:,0]
    return t,z,ok

def forecast(model,site,f,check=False):
    with np.load(f,allow_pickle=False) as w:a=w['ACCE']
    with np.load(src.path(site,f),allow_pickle=False) as origin:start=origin['start'][0]
    t,z,v=input_only(model,a,start)
    if check:
        a=a[a[:,0]<=t[len(t)//2]]
        t0,z0,v0=input_only(model,a,start)
        src.check(len(t0)>2,'Empty prefix')
        for x,y in [(t0,t),(z0,z),(v0,v)]:np.testing.assert_array_equal(x,y[:len(x)])
    return t,z,v

def score(seq,e,y):
    t,_,ok=seq
    i=np.searchsorted(t,y[:,0],side='right')
    change=np.diff(y[:,3])
    u,d=e,abs(e)
    delta=np.diff(np.r_[0,np.cumsum(u)][i])
    n=np.diff(np.r_[0,np.cumsum(d)][i])
    fresh=(i[1:]>0)&(y[1:,0]-t[i[1:]-1]<=.501)&ok[i[1:]-1]
    correct=(np.sign(delta)==np.sign(change))&(n==abs(delta))&fresh
    pred=y[0,3]+np.cumsum(delta)
    return dict(points=len(change),missing=int(sum(~fresh)),same=int(sum(change==0)),
        shift=int(sum(change!=0)),floor=int(sum((pred==y[1:,3])&fresh)),
        shift_floor=int(sum((pred==y[1:,3])&(change!=0)&fresh)),
        false_intervals=int(sum((n>0)&(change==0))),false_events=int(sum(n[change==0])),
        up=int(sum(correct&(change>0))),down=int(sum(correct&(change<0))),
        opposite=int(sum(delta*change<0)),multiple=int(sum(n>1)))

def total(rows):return {k:sum(r[k] for r in rows) for k in rows[0]}

def rank(c,metrics):
    m=metrics[c]
    return (m['false_intervals']<=.05*m['same'],m['up']+m['down'],-m['false_intervals'],
            m['floor'],CONFIG[c][1],CONFIG[c][0])

def fit():
    model,a=train()
    val=[(forecast(model,s,f),src.label(f)) for s,f in src.files(src.VAL)]
    table={c:total([score(r,detect(*r[1:],c),y) for r,y in val]) for c in CONFIG}
    order=sorted(CONFIG,key=lambda c:rank(c,table),reverse=True)
    doc=dict(**a,source=hashes('PLAN.md','motion.py','../../tracking/motion.py','../../unseen_site/source.py'),
        train=src.TRAIN,val=src.VAL,metrics=table,selected=order[0],
        challenger=next(c for c in order if c!='hold'),sklearn=sklearn.__version__)
    src.save_json(HERE/'fit.json',doc)
    print(doc['support'],doc['selected'],doc['challenger'],table['hold'],table[doc['challenger']])
if __name__=='__main__':fit()
