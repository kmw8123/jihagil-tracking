"""After-the-fact attribution on measured screen times. Never used to choose a location."""
import numpy as np
from scipy.spatial import cKDTree
from niloc_motion import run, write
from niloc_source.walk import training_labels
from . import scans, train, radio, fusion, evaluate, stamps, HERE, SITES, read


def observations(models,site,k,data):
    model,maps,net=models
    step=train.motion(model,data)
    m=maps[site]
    obs=scans.load(site,k)
    pos,q=radio.predict(m,net,obs)
    events={}
    receipt=[]
    n=len(step)
    for now,j in scans.delivered(obs,'delay',n):
        if not q[j].max():
            continue
        r=obs[j]
        z,p=pos[j],q[j]
        events[now]=(r.tick,z,p)
        point=fusion.centre(z[p>0],p[p>0]**2.5)[0]
        receipt.append((now,r.tick,z[p>0],point,len(r.values),
                        sum(key in m['keys'] for key in r.values)))
    origin=evaluate.starting_point(site,k)
    method=read('selection')['method']
    output=fusion.predict(origin,step,events,method)
    return site,output,step,receipt


def grade(m,obs,labels):
    _,view,step,receipt=obs
    truth=labels[1:]
    spatial=cKDTree(np.c_[m['pos'].real,m['pos'].imag])
    near=spatial.query(np.c_[truth.real,truth.imag])[0]<=5.
    delta=abs(view-truth)
    single=abs(np.diff(labels)-step)
    time=np.arange(1,len(truth)+1)
    age=np.full(len(truth),np.inf)
    now=np.zeros(len(truth),bool)
    covered=np.zeros(len(truth),bool)
    available=now.copy()
    strong=now.copy()
    match=now.copy()
    ap=np.zeros(len(truth))
    for k,tick,z,point,total,known in receipt:
        # Compare to the estimated end of the observed scan. The
        # preceding one-second marker is a diagnostic approximation only.
        j=k-1
        if tick<0. or tick>k:
            raise ValueError('Different clocks')
        actual=labels[int(tick)]
        now[j]=True
        age[j:]=time[j:]-tick
        available[j]=abs(actual-z).min()<=5.
        match[j]=abs(actual-point)<=5.
        ap[j]=known/total
        strong[j]=abs(actual-z[0])<=5.
        covered[j]=spatial.query([actual.real,actual.imag])[0]<=5.
    return np.c_[time,age,near,delta,single,now,covered,available,strong,match,ap]


def summary(group):
    time,age,near,d,step,now,covered,available,strong,match,ap=np.vstack(group).T
    now=now>0
    out={}
    masks=dict(all=time>0,unseen=~np.isfinite(age),fresh=age<=6.,
            stale=(age>6.)&np.isfinite(age),survey_near=near>0,survey_far=near==0)
    for k,take in masks.items():
        n=int(take.sum())
        if n:
            out[k]=dict(n=n,pass5=int((d[take]<=5.).sum()),over20=int((d[take]>20.).sum()),
             step_mae=round(float(step[take].mean()),4),median_m=round(float(np.median(d[take])),4))
    out['reception']=dict(scans=int(now.sum()),covered=int(covered.sum()),
            any_candidate=int(available.sum()),strongest=int(strong.sum()),cluster=int(match.sum()),
            avg_seen=round(float(ap[now].mean()),4))
    return out


def main():
    src=stamps('diagnose.py internal.json selection.json')
    models=train.load()
    tables={}
    for part in ('selection','internal'):
        items={(s,k):observations(models,s,k,row) for s,k,row in run.read(part)}
        rows={s:[] for s in SITES}
        for (s,k),obs in items.items():
            y=training_labels(s,k)
            rows[s].append(grade(models[1][s],obs,y[:,1]+1j*y[:,2]))
        tables[part]={}
        for s,values in rows.items():
            summary_=summary(values)
            ref=read(part)['clocks']['delay'][s]
            if (summary_['all']['pass5']!=ref['scores'][read(part)['method']]['5']['pass_count']
                or summary_['reception']['scans']!=ref['scans']):
                raise ValueError('Changed display')
            tables[part][s]=summary_
            print(part,s,summary_,flush=True)
    write(HERE/'diagnostic.json',dict(source=src,tables=tables))


if __name__=='__main__':
    main()
