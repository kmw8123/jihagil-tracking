"""Wider-band joint pace training and development comparison, no test split."""
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
from hashlib import sha256
import json
import numpy as np
from graph_walker.pace import prepare, speed
from graph_walker.dev import previous
from graph_walker.data import load_development
from graph_walker.freeze import digest
from pace_sources import wu
from pace_band.features import features,diagnostics,CHANNELS
from pace_transfer.model import fit, stack
from pace_transfer.check import metric,summary,HERE as base,manifest
here=Path(__file__).resolve().parent


def graph_extra(obs,values):
    t,x,_,_,_=values
    means=[]
    for k in ('TotalAcceleration','Gyroscope'):
        v=obs.sensors[k]
        vector=np.linalg.norm(v[:,1:],axis=1)
        if k=='TotalAcceleration':
            vector=vector-9.81
        s=np.r_[0.,np.cumsum(np.abs(vector))]
        j=previous(v[:,0],t)+1
        for width in (.5,1.5):
            i=previous(v[:,0],t-width)+1
            means.append((s[j]-s[i])/np.maximum(1,j-i))
    means=np.column_stack(means)
    np.testing.assert_allclose(np.minimum(5,means),x[:,CHANNELS],atol=1.e-9)
    a=obs.sensors['TotalAcceleration']
    samples=t[:,None]+np.arange(-159,1)[None,:]/40
    j=previous(a[:,0],samples)
    valid=(j>=0)&(samples-a[j,0]<.10)
    v=np.where(valid,np.linalg.norm(a[j,1:],axis=-1)-9.81,0.)
    v=(v-(v.sum(axis=1)/np.maximum(1,valid.sum(axis=1)))[:,None])*valid
    spec=abs(np.fft.rfft(v*np.hanning(160),n=400,axis=1))**2
    def peak(n):
        b=spec[:,12:n+1]
        return np.column_stack(((b.argmax(axis=1)+12)/10,b.max(axis=1)/np.maximum(.01,spec[:,3:70].sum(axis=1))))
    np.testing.assert_allclose(peak(26),x[:,19:21],atol=1.e-9)
    return peak(40),means


def wide(x,extra):
    y=x.copy()
    y[:,19:21],y[:,CHANNELS]=extra
    return y


def graphs():
    for _,obs,y in load_development():
        values=prepare(obs)
        t,x,_,ok,_=values
        j=previous(y.time,t)
        keep=ok&(j>=0)&(j+1<len(y.time))
        v=np.linalg.norm(np.diff(y.points,axis=0),axis=1)/np.diff(y.time)
        speed=v[j[keep]]
        use=np.isfinite(speed)&(speed>0)&(speed<3.)
        if use.any():
            yield x[keep][use],wide(x,graph_extra(obs,values))[keep][use],speed[use],np.ones(use.sum())/use.sum()


def observations(split):
    if split not in ('train','val'):
        raise ValueError('development only')
    with ZipFile(wu.wu.ARCHIVE) as z:
        assert wu.wu.ARCHIVE.stat().st_size==wu.wu.SIZE
        rows=wu._selected(z,split)
        n=Counter(e[2] for e in rows)
        h=sha256()
        result=[]
        for i,k,person,carry,pace in rows:
            a=wu._local_array(z,i,k)
            wu._update(h,a)
            b=wu._batch(a,carry,pace,n[person])
            extra=diagnostics(a,b)
            w=features(b,extra,'both')
            np.testing.assert_array_equal(wide(b.x,extra),w)
            result.append((b,w))
        assert h.hexdigest()==wu.LOCK[split]
    return result


def optical():
    for b,x in observations('train'):
        take=b.ok&np.isfinite(b.y)&(b.y>=0)&(b.y<3.)&(b.weight>0)
        assert take.any()
        yield b.x[take],x[take],b.y[take],b.weight[take]*b.weight.sum()/b.weight[take].sum()


def models():
    inputs=[list(graphs()),list(optical())]
    assert [len(r) for r in inputs]==[42,73]
    return {name:fit([stack((r[i],r[2],r[3]) for r in rows) for rows in inputs])
            for i,name in enumerate(('joint','wide'))}


def run():
    prev=json.loads((base/'distance.json').read_text('utf8'))
    assert prev['source']==manifest()
    trained=models()
    weights={k:digest(m) for k,m in trained.items()}
    assert weights['joint']==prev['weights']['joint']
    by={}
    for b,x in observations('val'):
        for name,m in trained.items():
            v=speed((b.t,b.x if name=='joint' else x,None,b.imu_ok,None),m)
            for sec in (5,10,30):
                r=metric(b.y,v,b.imu_ok,4*sec,np.isfinite(b.y))
                for k in ('all',b.carry,b.pace,b.carry+'-'+b.pace):
                    by.setdefault((name,k,sec),[]).append(r)
    scores={}
    for (name,key,sec),items in by.items():
        scores.setdefault(name,{}).setdefault(key,{})[str(sec)]=summary(items)
    assert scores['joint']==prev['scores']['joint']
    brief={n:{k:s['10']['macroMAE'] for k,s in v.items()} for n,v in scores.items()}
    approved=all(brief['wide'][k]<brief['joint'][k] for k in ('all','hand-fast')) and (
             scores['wide']['all']['10']['missing']<=scores['joint']['all']['10']['missing'])
    print('Proceed to FF_p2',approved,brief['wide'])
    report=dict(distancePassed=approved,weights=weights,scores=scores,brief=brief,
        source={f:sha256((here/f).read_text('utf8').encode()).hexdigest() for f in
        ['check.py','PLAN.md','../pace_band/features.py','../pace_transfer/distance.json','../pace_band/train.json']})
    file=here/'distance.json'
    if file.exists():
        assert json.loads(file.read_text('utf8'))==report
    else:
        with file.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,sort_keys=True,indent=2)
            f.write('\n')


if __name__=='__main__':
    run()
