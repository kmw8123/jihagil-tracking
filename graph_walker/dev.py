"""Quarter-second causal PDR. Development data only. No holdout access here."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from .data import load_development

HERE=Path(__file__).resolve().parent
DT=.25


def previous(t,x):
    return np.searchsorted(t,x,side="right")-1


def features(obs):
    a,g,u,y=(obs.sensors[k] for k in ("TotalAcceleration","Gyroscope","Gravity","Orientation"))
    # Last available gravity vector, never interpolation to a later value.
    j=previous(u[:,0],g[:,0])
    valid=(j>=0)&(g[:,0]-u[j,0]<.20)
    axis=u[j,1:]
    omega=(axis*g[:,1:]).sum(axis=1)/np.maximum(.1,np.linalg.norm(axis,axis=1))
    dt=np.diff(g[:,0],prepend=g[0,0])
    yaw=np.cumsum(-np.where(valid& (dt<=.10),omega*dt,0))
    device=np.unwrap(y[:,1])
    t=np.arange(1,int(np.floor(max(a[-1,0],g[-1,0])/DT))+1)*DT
    ka=previous(a[:,0],t)
    kg=previous(g[:,0],t)
    ky=previous(y[:,0],t)
    ok=(ka>=0)&(kg>=0)&valid[kg]&(t-g[kg,0]<.20)&(t-a[ka,0]<.20)
    att=(ky>=0)&(t-y[ky,0]<.20)
    dev=device[ky]-device[0]
    # Keep device yaw independent of gyro integration for comparison.
    heads={"gyro":yaw[kg]+obs.heading, "pose":np.where(att,dev+obs.heading,np.nan)}
    rows=[]
    for idx in (a,g):
        x=np.linalg.norm(idx[:,1:],axis=1)
        if idx is a:
            x=x-9.81
        right=previous(idx[:,0],t)+1
        for width in [.5,1.5]:
            left=previous(idx[:,0],t-width)+1
            count=np.maximum(1,right-left)
            def avg(v):
                s=np.r_[0,np.cumsum(v)]
                return (s[right]-s[left])/count
            mean=avg(x)
            rows.extend([np.minimum(5,avg(abs(x))),np.sqrt(np.maximum(0,avg(x*x)-mean**2)),
                         avg(np.abs(np.diff(x,prepend=x[0]))),avg(np.r_[0,(x[1:]*x[:-1]<0)])])
    x=np.column_stack(rows)
    return t,x,heads,ok,obs.origin


def train(pairs):
    xx,yy,w=[],[],[]
    for (t,x,_,ok,_),truth in pairs:
        j=previous(truth.time,t)
        good=ok&(j>=0)&(j+1<len(truth.time))
        j=j[good]
        v=np.linalg.norm(np.diff(truth.points,axis=0),axis=1)/np.diff(truth.time)
        v=v[j]
        use=np.isfinite(v)&(v>0)&(v<3)
        if use.any():
            xx.append(x[good][use]);yy.append(v[use]);w.extend([1/use.sum()]*use.sum())
    model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_depth=9,
            random_state=20261225,n_jobs=1)
    model.fit(np.vstack(xx),np.concatenate(yy),sample_weight=w)
    return model


def estimates(values,model):
    t,x,heads,ok,origin=values
    speed=model.predict(x)
    for h,theta in heads.items():
        unit=np.column_stack([np.cos(theta),np.sin(theta)])
        available=ok&np.isfinite(theta)
        for name,v in [("fixed",1.1),("fit",speed)]:
            steps=np.where(available[:,None],unit,0)*np.broadcast_to(v,len(t))[:,None]*DT
            p=origin+steps.cumsum(axis=0)
            p[~available]=np.nan
            yield h+"_"+name,(t,p)


def assess(prediction,truth):
    t,p=prediction
    j=previous(t,truth.time)
    seen=(j>=0)&(truth.time-t[j]<DT+1e-9)
    d=np.linalg.norm(p[j]-truth.points,axis=1)
    d[~seen]=np.nan
    d=d[truth.use]
    assert len(d)
    bad=(~np.isfinite(d))|(d>5)
    return dict(trips=1,marks=len(d),hit3=int((d<=3).sum()),hit5=int((d<=5).sum()),
                missing=int((~np.isfinite(d)).sum()),ends=int(d[-1]<=5),
                episodes=int((bad & ~np.r_[False,bad[:-1]]).sum()),
                recovered=int((bad[:-1]&~bad[1:]).sum()))


def add(t,v):
    for k,n in v.items():
        t[k]=t.get(k,0)+n


def run():
    records=[(fold,features(obs),truth) for fold,obs,truth in load_development()]
    report={"data":{},"folds":{},"all":{},"source":{}}
    for k in ["data.py","dev.py","PLAN.md","fetch.py"]:
        report["source"][k]=sha256((HERE/k).read_text(encoding="utf8").encode()).hexdigest()
    report["data"]={"trips":len(records),"all":sum(len(r.time) for _,_,r in records),
                    "used":sum(int(r.use.sum()) for _,_,r in records)}
    for f in range(5):
        counts=report["folds"][str(f)]={}
        model=train([(v,y) for i,v,y in records if i!=f])
        for i,v,y in records:
            if i!=f:
                continue
            for key,pred in estimates(v,model):
                row=assess(pred,y)
                add(counts.setdefault(key,{}),row)
                add(report["all"].setdefault(key,{}),row)
    print(report["data"],report["all"])
    dest=HERE/"dev.json"
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf8"))==report
    else:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2)
            f.write("\n")


if __name__=="__main__":
    run()
