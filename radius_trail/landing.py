"""Learn an early arrival decision for 2022 using vertical motion and adjacent map evidence."""
from collections import Counter
import sys
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from tracking.source import LOCAL as DATA
from level_evidence.model import evidence
from floorflow import v3
from floors.model import smooth
from signal_match.gate import folds as groups
from motion_radius import learn
from . import peaks,folds,source,read,save,check,digest,LOCAL

SITE='2022'
WEIGHTS=LOCAL/'arrival.joblib'
POLICIES=[(1.1,1)]+[(p,n) for p in (.30,.45,.60,.75) for n in (2,4,6)]


def provenance():
    return folds.version()|source('landing.py LANDING.md folds-phone.json ../motion_radius/fit-phone.json '
        '../floorflow/v3.py ../floorflow/model.py ../floors/model.py ../floorflow/teacher_v3.json '
        '../floors/linear_2022.json ../floorflow/decision_v3.json ../level_evidence/model.py')


def imu(part,i):
    check((part=='train' and i in range(89)) or (part=='validation' and i in range(24)),
          'Only 2022 development records')
    path=DATA/SITE/'features'/f'{part}-{i:03}.npz'
    with np.load(path,allow_pickle=False) as data:
        missing=not np.isfinite(data['p'][0])
        out={k:data[k] for k in ('X','turn','t','valid')}
    # Remove pressure channels before the first estimator, including barometer-equipped training.
    out['X']=out['X'][:,:86]
    return out,missing,digest(path)


def links(rows):
    out={}
    for w in rows:
        y,z=w['mark'],w['z']
        for i in np.flatnonzero(abs(np.diff(y[:,3]))==1):
            if abs(z[i]-z[i+1])<=18. and 3.<=y[i+1,0]-y[i,0]<=65.:
                out.setdefault((y[i,3],y[i+1,3]),[]).append((z[i],z[i+1]))
    return {k:np.array(pairs) for k,pairs in out.items()}


def prior(o,floor):
    check(floor in (0,1,2),'Unexpected floor')
    return v3.infer({},dict(o,p=[np.nan]),[0,0,0,floor],dict(levels=[0,1,2]),None)


def pending(p,valid,level):
    signal=np.where(valid&(np.maximum(p[:,0],p[:,2])>=.55),np.where(p[:,2]>p[:,0],1,-1),0)
    direction=count=quiet=0
    side=np.zeros(len(p),int)
    age=np.zeros(len(p),int)
    for i,s in enumerate(signal):
        if not valid[i]:
            direction=count=quiet=0
            continue
        if s:
            if s!=direction:
                count=0
                direction=s
            count+=1
            quiet=0
        else:
            quiet+=1
            if quiet>12:
                direction=count=0
        if i and level[i]!=level[i-1] and direction:
            count=26
        if 0<count<26 and 0<=level[i]+direction<=2:
            side[i]=direction
            age[i]=count
    return side,age


def maps(atlas,w,v,level):
    n=len(v)
    x=learn.features(w,v,level,None,'phone')
    p=peaks.network.forward(x,atlas.net)[-1]
    score=(atlas.support@p.T).T
    mass=np.zeros((n,3))
    peak=np.zeros_like(mass)
    z=np.zeros_like(mass,dtype=complex)
    for f in range(3):
        mask=atlas.floor==f
        if mask.any():
            ix=np.where(mask,score,-1.).argmax(1)
            z[:,f]=atlas.z[ix]
            mass[:,f]=p[:,mask].sum(1)
            peak[:,f]=score[np.arange(n),ix]
    return mass,peak,z


def inputs(o,w,v,level,atlas,edges):
    n=len(level)
    np.testing.assert_array_equal(o['t'],w['t'])
    raw,p,valid=evidence(o,level,np.zeros((n,0)))
    side,age=pending(p,valid,level)
    mass,peak,z=maps(atlas,w,v,level)
    dest=(level+side).astype(int)
    start=level.astype(int)
    j=np.arange(n)
    pos=z[j,dest]
    here=z[j,start]
    a=peak[j,dest]
    b=peak[j,start]
    # Neighborhood alignment with earlier observations on each candidate level.
    distance=v.cumsum()
    parts=[raw['motion'],side,age,abs(pos-here).clip(0,30)]
    for lag in (0,4,12,24):
        i=(j-lag).clip(0)
        move=distance[j]-distance[i]
        parts.extend((abs(z[i,dest]+move-pos).clip(0,30),
                      abs(z[i,start]+move-pos).clip(0,30),abs(move)))
        for t in (mass,peak):
            avg=smooth(t,max(lag,1))
            parts.extend((avg[j,dest],avg[j,start],avg[j,dest]-avg[j,start]))
    proximity=np.full(n,35.)
    for (l,r),portal in edges.items():
        ids=np.flatnonzero((start==l)&(dest==r))
        if len(ids):
            before=(ids-age[ids]).clip(0)
            approach=z[before,int(l)]
            gap=.45*abs(approach[:,None]-portal[:,0])+.55*abs(pos[ids,None]-portal[:,1])
            proximity[ids]=gap.min(1).clip(0,35)
    parts.extend((proximity,a-b,abs(v)))
    features=np.column_stack(parts).astype('f')
    check(np.isfinite(features).all(),'Invalid arrival feature')
    return dict(x=features,side=side,age=age,level=level,pos=pos,confidence=a,near=proximity)


def decode(d,score,policy):
    cutoff,length=policy
    cur=d['level']
    out=cur.copy()
    active=hits=last=0
    for i,s in enumerate(d['side']):
        if not s or s!=last or (i and cur[i]!=cur[i-1]):
            active=hits=0
        last=s
        if not s:
            continue
        hits=hits+1 if d['age'][i]>=10 and score[i]>=cutoff else 0
        if hits>=length:
            active=s
        if active:
            out[i]=cur[i]+active
    return out


def training():
    lock=read('folds-phone')
    check(lock['source']==folds.version(),'Frozen atlas changed')
    files=learn.p.ready()
    rows=learn.p.train(SITE,files)
    group=groups([w['mark'] for w in rows])
    for j,ref,qry in folds.split(rows):
        f=folds.folder(SITE,'phone',j)/'local.npz'
        check(digest(f)==lock['sites'][SITE][j]['weights'],'Incorrect model')
        with np.load(f,allow_pickle=False) as net:
            atlas=peaks.Atlas(dict(net))
        edges=links([rows[i] for i in ref])
        for i in qry:
            w=rows[i]
            o,absent,stamp=imu('train',int(i))
            truth=w['mark']
            level=prior(o,truth[0,3])
            d=inputs(o,{k:w[k] for k in ('t','mag','valid')},w['v'],level,atlas,edges)
            ix=w['t'].searchsorted(truth[1:,0],side='right')-1
            check(min(ix)>=0 and max(truth[1:,0]-w['t'][ix])<=.501,'Misaligned training')
            yield d|dict(index=ix,truth=truth[1:,3],group=group[i],absent=absent,stamp=stamp)
    check(files==learn.p.ready(),'Training inputs changed')


def examples(w):
    j=w['index']
    ok=w['side'][j]!=0
    correct=w['level'][j]+w['side'][j]==w['truth']
    return w['x'][j][ok],correct[ok]


def train(rows):
    batch=[examples(w) for w in rows]
    x=np.vstack([u for u,_ in batch])
    y=np.concatenate([v for _,v in batch])
    check(y.any() and not y.all(),'Need both labels')
    model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=3,max_depth=10,random_state=71429,
                               class_weight='balanced',n_jobs=1)
    model.fit(x,y)
    return model,dict(n=len(y),positive=int(y.sum()),features=x.shape[1])


def score(rows,model):
    out=[Counter() for _ in POLICIES]
    for w in rows:
        prob=model.predict_proba(w['x'])[:,1]
        ix=w['index']
        old=w['level'][ix]==w['truth']
        for policy,r in zip(POLICIES,out,strict=True):
            seq=decode(w,prob,policy)
            ok=seq[ix]==w['truth']
            r.update(correct=int(ok.sum()),fixed=int((ok&~old).sum()),lost=int((old&~ok).sum()),
                     switches=int((np.diff(seq)!=0).sum()))
    return out


def main():
    src=provenance()
    rows=list(training())
    check(len(rows)==89 and sum(len(w['index']) for w in rows)==1249,'Incomplete training')
    counts=[Counter() for _ in POLICIES]
    for i in range(4):
        fit=[w for w in rows if w['group']!=i]
        test=[w for w in rows if w['group']==i]
        model,_=train(fit)
        for total,value in zip(counts,score(test,model),strict=True):
            total.update(value)
    best=max(range(len(counts)),key=lambda j:(
        counts[j]['correct']-.35*counts[j]['lost']-.035*max(0,counts[j]['switches']-counts[0]['switches']),
        -counts[j]['lost'],-counts[j]['switches'],-j))
    model,details=train(rows)
    check(src==provenance() and not WEIGHTS.exists(),'Changed inputs or existing fit')
    joblib.dump(model,WEIGHTS,compress=1)
    save('landing-fit',dict(source=src,weights=digest(WEIGHTS),samples=details,walks=len(rows),
                            absent=sum(w['absent'] for w in rows),marks=1249,policies=POLICIES,
                            counts=counts,chosen=best))
    print(details,counts[0],POLICIES[best],counts[best],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
