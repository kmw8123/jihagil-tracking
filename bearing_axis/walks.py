"""Floor-plan azimuth without locations at inference. Restrict access to prior development sets."""
from pathlib import Path
import csv,json,subprocess,hashlib
import numpy as np
from zipfile import ZipFile
from graph_walker import data,pace,beam,dev,freeze,transfer
from graph_walker.fetch import verify,ROOT
from lift_inertial import run,review
from lift_inertial.signals import require

HERE=Path(__file__).resolve().parent
def version():
    return {f:review.stamp(HERE/f) for f in ('PLAN.md','bias.mjs','stream.mjs','walks.py')}

def map_vectors(area):
    require(area in (1,2),'Unknown area')
    verify(ROOT/'Floor Plans.zip')
    with ZipFile(ROOT/'Floor Plans.zip') as z:
        net=beam.Network(json.loads(z.read(f'Floor Plans/FF_p{area}.json')),data.SCALE[area])
    return (net.end-net.start).tolist()

def read_validation():
    path=ROOT/'batch_FF_2.csv'
    verify(path)
    with path.open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if int(r['Include'])]
    require(len(rows)==64 and len({r['Trajectory Name'] for r in rows})==64,'Count')
    return [(0,pace.prepare(o),label) for o,label in transfer.read_walks(2,rows)]

def motion(values,model):
    t,_,yaw,ok,origin=values
    speed=pace.speed(values,model)
    xy=np.stack([np.cos(yaw),np.sin(yaw)],axis=1)*speed[:,None]*pace.DT
    seq=[[int(round(at*1000)),float(x),float(y)] if valid else [int(round(at*1000)),None,None]
         for at,(x,y),valid in zip(t,xy,ok,strict=True)]
    return seq

def process(vectors,streams):
    payload=json.dumps(dict(vectors=vectors,walks=streams),allow_nan=False).encode('ascii')
    result=subprocess.run(['node','--v8-pool-size=1',str(HERE/'stream.mjs')],input=payload,
                stdout=subprocess.PIPE,check=True,timeout=180).stdout
    return json.loads(result),hashlib.sha256(payload).hexdigest()

def distances(t,origin,steps,label):
    points=origin+np.nan_to_num(steps).cumsum(axis=0)
    points[~np.isfinite(steps).all(axis=1)]=np.nan
    # External observation clock, no interpolation after the reference time.
    idx=dev.previous(t,label.time)
    valid=(idx>=0)&(label.time-t[idx]<.25+1.e-9)
    q=points[idx];q[~valid]=np.nan
    edges=np.diff(label.points,axis=0)
    guess=np.diff(q,axis=0)
    use=(np.linalg.norm(edges,axis=1)>=5)&label.use[1:]&label.use[:-1]
    dot=np.einsum('ij,ij->i',guess,edges)
    cross=guess[:,1]*edges[:,0]-guess[:,0]*edges[:,1]
    direction=np.abs(np.rad2deg(np.arctan2(cross,dot)))
    direction[np.linalg.norm(guess,axis=1)<1.e-5]=np.nan
    d=np.linalg.norm(q-label.points,axis=1)[label.use]
    require(len(d)>0,'No scoring observations')
    return d,direction[use]

def median(values):
    return round(float(np.nanmedian(values)),3) if np.isfinite(values).any() else None

def report(results):
    d=np.concatenate([v for v,h in results])
    angle=np.concatenate([h for v,h in results])
    ends=np.array([v[-1] for v,h in results])
    return dict(marks=len(d),hit3=int(sum(d<=3)),hit5=int(sum(d<=5)),missing=int(sum(~np.isfinite(d))),
                end5=int(sum(ends<=5)),endMissing=int(sum(~np.isfinite(ends))),endMedianM=median(ends),
                medianM=median(d),chords=len(angle),missingChords=int(sum(~np.isfinite(angle))),
                azimuthMedianDeg=median(angle),within5degrees=int(sum(angle<=5)))

def paired(a,b):
    nums=np.array([[int(sum(y<=5))-int(sum(x<=5)),len(x)] for (x,_),(y,_) in zip(a,b,strict=True)])
    sim=np.random.default_rng(261226).integers(len(nums),size=(4000,len(nums)))
    summed=nums[sim].sum(1)
    low,high=np.quantile(100*summed[:,0]/summed[:,1],[.025,.975])
    return dict(improved=int(sum(nums[:,0]>0)),stable=int(sum(nums[:,0]==0)),worse=int(sum(nums[:,0]<0)),
                walkBootstrapPoints=[round(float(low),3),round(float(high),3)])

def evaluate(area,rows,models):
    streams=[motion(v,models[i]) for i,v,y in rows]
    output,digest=process(map_vectors(area),streams)
    scenarios={}
    for case,name in enumerate(('natural','plus3','minus3')):
        before=[];after=[]
        reliable=0;frames=0
        for (_,v,truth),predictions in zip(rows,output['results'],strict=True):
            t,x,h,ok,origin=v
            delta=np.array([r if r is not None else [np.nan]*5 for r in predictions[case]],float)
            require(len(t)==len(delta) and np.array_equal(ok,np.isfinite(delta[:,0])),'Time alignment')
            np.testing.assert_allclose(np.linalg.norm(delta[:,:2],axis=1),
                                       np.linalg.norm(delta[:,2:4],axis=1),atol=1e-10)
            before.append(distances(t,origin,delta[:,:2],truth))
            after.append(distances(t,origin,delta[:,2:4],truth))
            reliable+=int(np.nansum(delta[:,4]));frames+=len(delta)
        scenarios[name]=dict(original=report(before),adjusted=report(after),change=paired(before,after),
                             ticks=frames,active=reliable)
    require(scenarios['natural']['original']['marks']=={1:921,2:1034}[area],'Scoring changed')
    return dict(walks=len(rows),source=digest,axisStrength=round(output['axis']['concentration'],4),scenarios=scenarios)

def main():
    stamp=version()
    devset=[(f,pace.prepare(o),y) for f,o,y in data.load_development()]
    require(len(devset)==42,'Training')
    models={f:dev.train([(v,y) for j,v,y in devset if f!=j]) for f in range(5)}
    full=dev.train([(v,y) for j,v,y in devset])
    pinned=review.read(dev.HERE/'freeze.json')
    require(freeze.digest(full)==pinned['weights'],'Frozen weights')
    control=dict(version=stamp,folds=[freeze.digest(models[k]) for k in range(5)],
                 full=freeze.digest(full),prior=review.stamp(dev.HERE/'freeze.json'),trainingOnly=True)
    run.save(HERE/'freeze.json',control)
    print('Training locked',flush=True)
    train=evaluate(1,devset,models)
    print('Train',train['scenarios']['natural'],flush=True)
    validation=evaluate(2,read_validation(),{0:full})
    print('Development',validation['scenarios']['natural'],flush=True)
    def gain(r,label):
        s=r['scenarios']['natural']
        return s['adjusted'][label]-s['original'][label]
    keep=all(gain(r,k)>=0 for r in (train,validation) for k in ('hit3','hit5')) and gain(validation,'hit5')>0
    require(stamp==version(),'Version changed')
    run.save(HERE/'walks.json',dict(frozen=review.stamp(HERE/'freeze.json'),trainByFold=train,
        validation=validation,keep=keep,reusedDevelopment=True,testOpened=False,
        stationTracks=0,fieldVerified=False))

if __name__=='__main__':main()
