"""Fixed downstream controller diagnostic. No test area or parameter search."""
import numpy as np
from graph_walker import follow,freeze,dev,beam,display,match
from .walks import HERE,read_validation,map_vectors,motion,process,report,paired,review,run,require
from graph_walker.fetch import ROOT
from graph_walker.data import SCALE
from zipfile import ZipFile
import json

def compare(t,p,label):
    idx=dev.previous(t,label.time)
    good=(idx>=0)&(label.time-t[idx]<.25+1.e-9)
    d=np.linalg.norm(p[idx]-label.points,axis=1)
    d[~good]=np.nan
    return d[label.use]

def replay(paths,values,model,choice,truth):
    options=follow.variants(paths,values,model)
    _,pred,guards=next(row for row in options if row[0]==choice)
    d=compare(*pred,truth)
    require(match.evaluate(pred,truth)['hit5']==int(sum(d<=5)),'Score')
    return d,guards

def aggregate(rows):
    d=np.concatenate([r[0] for r in rows])
    ends=np.asarray([r[0][-1] for r in rows])
    return dict(marks=len(d),hit3=int(sum(d<=3)),hit5=int(sum(d<=5)),missing=int(sum(~np.isfinite(d))),
             ends=int(sum(ends<=5)),medianM=round(float(np.nanmedian(d)),3),
             endMedianM=round(float(np.nanmedian(ends)),3),fast=sum(r[1]['fast'] for r in rows),
             unlinked=sum(r[1]['unlinked'] for r in rows))

def main():
    old=review.read(dev.HERE/'seal.json')
    choice=old['choice']
    require(choice in follow.NAMES,'Missing baseline')
    print('Reconstruct',choice,flush=True)
    locked=review.read(HERE/'walks.json')
    rig=review.read(HERE/'freeze.json')
    require(review.stamp(HERE/'bias.mjs')==rig['version']['bias.mjs'],'Different model')
    model=freeze.train_one()
    require(freeze.digest(model)==rig['full'],'Unknown speed model')
    rows=read_validation()
    output,key=process(map_vectors(2),[motion(v,model) for j,v,y in rows])
    require(key==locked['validation']['source'],'Raw motion changed')
    with ZipFile(ROOT/'Floor Plans.zip') as z:
        paths=display.Paths(beam.Network(json.loads(z.read('Floor Plans/FF_p2.json')),SCALE[2]))
    before=[];after=[]
    for i,((_,v,y),variants) in enumerate(zip(rows,output['results'],strict=True)):
        t,x,h,ok,origin=v
        p=np.asarray([r if r is not None else [np.nan]*5 for r in variants[0]])
        turn=np.arctan2(p[:,0]*p[:,3]-p[:,1]*p[:,2],p[:,0]*p[:,2]+p[:,1]*p[:,3])
        new=(t,x,h+np.where(ok,turn,0.),ok,origin)
        before.append(replay(paths,v,model,choice,y))
        after.append(replay(paths,new,model,choice,y))
        if (i+1)%10==0:print('Paired walks',i+1,flush=True)
    a,b=aggregate(before),aggregate(after)
    target=review.read(dev.HERE/'follow.json')['scores']['2'][choice]
    for k in ('marks','hit3','hit5','missing','ends','fast','unlinked'):
        require(a[k]==target[k],'Original graph changed')
    keep=b['hit5']>a['hit5'] and b['hit3']>=a['hit3'] and not b['fast'] and not b['unlinked']
    report=dict(script=review.stamp(HERE/'connected.py'),plan=review.stamp(HERE/'CONNECTED.md'),
                raw=review.stamp(HERE/'walks.json'),prior=review.stamp(dev.HERE/'seal.json'),
                choice=choice,records=len(rows),original=a,adjusted=b,change=paired(before,after),
                keep=keep,fieldVerified=False,stationTracks=0,reusedDevelopment=True,testOpened=False)
    print(report,flush=True)
    run.save(HERE/'connected.json',report)

if __name__=='__main__':main()
