"""Training-only diagnostic for rotation-invariant magnetic candidate distances."""
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import numpy as np
from graph_walker import data
from graph_walker.fetch import ROOT,verify
from map_filter.evaluate import stamp,save,require

HERE=Path(__file__).resolve().parent
MODES={'pair':(slice(-1,None),slice(1,3)),'magnitude':(slice(-1,None),slice(0,1)),
       'history':(slice(None),slice(1,3))}


def cues(m,g,markers):
    require(np.isfinite(m).all() and np.isfinite(g).all() and
            all(np.all(np.diff(s[:,0])>=0) for s in (m,g)),'Sensor order')
    result=np.full((len(markers),4,3),np.nan)
    if not len(m) or not len(g):
        return result
    k=np.searchsorted(g[:,0],m[:,0],side='right')-1
    axis=g[k,1:]
    length=np.linalg.norm(axis,axis=1)
    valid=(k>=0)&(m[:,0]-g[k,0]<=.10)&(length>.1)
    vertical=np.sum(m[:,1:]*axis,axis=1)/np.maximum(.1,length)
    norm=np.linalg.norm(m[:,1:],axis=1)
    horizontal=np.sqrt(np.maximum(0.,norm**2-vertical**2))
    signal=np.column_stack([norm,vertical,horizontal])[valid]
    t=m[valid,0]
    for i,at in enumerate(markers):
        for j in range(4):
            end=np.floor(at*4.)*.25-(3-j)*.5
            a,b=np.searchsorted(t,[end-.5,end],side='right')
            if b-a>=3 and end-t[b-1]<=.10:
                result[i,j]=np.median(signal[a:b],axis=0)
    return result


def training_only():
    for k in ('batch_FF_1.csv','IMU.zip','Ground Truths.zip'):
        verify(ROOT/k)
    with (ROOT/'batch_FF_1.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if int(r['Include'])]
    require(len(rows)==len(set(r['Trajectory Name'] for r in rows))==42,'Source')
    rows.sort(key=lambda r:hashlib.sha256(r['Trajectory Name'].encode()).digest())
    result=[]
    with ZipFile(ROOT/'IMU.zip') as sensors,ZipFile(ROOT/'Ground Truths.zip') as gt:
        for i,row in enumerate(rows):
            require(row['JSON Name']=='FF_p1.json','Train only')
            name=row['Trajectory Name']
            marks=data.stream(gt.read(f'Ground Truths/{name}.csv'),(0,1,2))
            use=(np.arange(len(marks))>=2)&np.any(marks[:,1:]!=data.point(row['Direction Anchor']),axis=1)
            mag,gravity=(data.stream(sensors.read(f'IMU/{name}/{tag}.csv'),(1,4,3,2))
                         for tag in ('Magnetometer','Gravity'))
            signals=cues(mag,gravity,marks[use,0])
            places=marks[:,1:]*data.SCALE[1]
            delta=np.diff(places,axis=0,prepend=places[:1])
            size=np.linalg.norm(delta,axis=1)
            delta/=np.maximum(size[:,None],1.e-8)
            delta[size<.1]=np.nan
            result.append((i%5,places[use],signals,delta[use]))
    require(sum(len(p) for _,p,_,_ in result)==921,'Reference count')
    return result


def select(point,refs):
    d=np.linalg.norm(refs-point,axis=1)
    close=np.flatnonzero(d<=1.)
    wrong=np.flatnonzero((d>5.)&(d<=15.))
    if len(close) and len(wrong):
        return close[np.argmin(d[close])],wrong[np.argmin(d[wrong])]
    return None


def compare(query,refs):
    gap=np.linalg.norm(refs-query[None,:],axis=1)
    if not np.isfinite(gap).all():
        return 'missing'
    if abs(gap[0]-gap[1])<1.e-9:
        return 'tie'
    return 'correct' if gap[0]<gap[1] else 'wrong'


def evaluate(rows):
    count=Counter()
    sample={}
    for fold,places,sig,direct in rows:
        count['walks']+=1
        for marker,s,d in zip(places,sig,direct,strict=True):
            count['markers']+=1
            values={}
            for other,points,bank,orientation in rows:
                if fold==other:
                    continue
                choice=select(marker,points)
                if choice is None:
                    continue
                count['pairs']+=1
                near,far=choice
                cosine=d@orientation[near]
                group='similar' if cosine>=2**-.5 else 'opposite' if cosine<=-2**-.5 else 'other'
                for mode,(piece,dims) in MODES.items():
                    code=compare(s[piece,dims].ravel(),bank[[near,far]][:,piece,dims].reshape(2,-1))
                    for side in ('all',group):
                        values.setdefault((mode,side),Counter())[code]+=1
            if values:
                count['eligible']+=1
            for k,c in values.items():
                sample.setdefault(k,[]).append(c)
    out={}
    for (mode,side),items in sample.items():
        agg=Counter(correct=0,wrong=0,tie=0,missing=0)
        for x in items:
            agg.update(x)
        mass=sum(x['correct']/sum(x.values()) for x in items)
        score=dict(comparisons=sum(agg.values()),markers=len(items),**agg,
                   eligiblePercent=round(100*mass/len(items),3))
        if side=='all':
            score['allPercent']=round(100*mass/count['markers'],3)
        out.setdefault(mode,{})[side]=score
    return dict(counts=count,metrics=out)


def run():
    keys=('FIELD_CUE.md','magnetic.py','../graph_walker/data.py','../graph_walker/fetch.py')
    save(HERE/'cue-lock.json',{k:stamp(HERE/k) for k in keys})
    d=evaluate(training_only())
    save(HERE/'cue.json',dict(freeze=stamp(HERE/'cue-lock.json'),trainingOnly=True,fieldVerified=False,
                              usesLabelsToPair=True,deployable=False,**d))
    print(d['counts'],d['metrics']['pair'])


if __name__=='__main__':
    run()
