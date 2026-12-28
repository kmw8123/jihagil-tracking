"""Post-hoc survey scoring. Never invoked before lock.json is persisted."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from perfloc_track import marks
from .raw_stream import HERE,read,play
from .seal import METHODS


def tally(x):
    return x.sum(axis=0).astype(int).tolist()


def runs(a):
    row=np.zeros(a.shape[1],dtype=int)
    best=row.copy()
    for now in a:
        row=(row+1)*now
        best=np.maximum(best,row)
    return best


def events(group,select,masks=False):
    first=[]
    opposite=[]
    number=[]
    correct_only=[]
    for r in group:
        sign=r['truth']
        v=select(r)
        if masks:
            up=(v.astype('i1')&1)>0
            down=(v.astype('i1')&2)>0
        else:
            up=v>0
            down=v<0
        good=(up if sign>0 else down) if sign else np.zeros_like(up)
        bad=(down if sign>0 else up) if sign else np.zeros_like(up)
        first.append((up|down).any(axis=0))
        opposite.append(bad.any(axis=0))
        correct_only.append(good.any(axis=0)&~bad.any(axis=0))
        number.append((up|down).sum(axis=0))
    return dict(triggered=tally(np.array(first)), eventTicks=tally(np.array(number)),
                correctOnly=tally(np.array(correct_only)), opposite=tally(np.array(opposite)),
                silent=tally(~np.array(first)))


def changing(rows):
    # Scoring only. Same threshold for both signs. Require uninterrupted pressure.
    active=[]
    for r in rows:
        p=r['p']
        if len(p)<3:
            continue
        above=np.abs(-8434.5*np.log(p[2:]/p[:-2]))>=.55
        hit=np.flatnonzero(above & np.isfinite(p[1:-1]))+2
        if not len(hit):
            continue
        active.append((np.abs(r['v'][hit])>=1e-8).sum(axis=0))
    v=np.array(active,dtype=int).reshape(-1,len(METHODS))
    return dict(intervals=len(active),intervalsWithMotion=tally(v>0),
                movingTicks=tally(v),allZero=tally(v==0),
                activeTicks=sum(int((np.isfinite(r['p'][1:-1])&(
                    np.abs(-8434.5*np.log(r['p'][2:]/r['p'][:-2]))>=.55)).sum()) for r in rows))


def measures(rows):
    x=np.concatenate([r['v'] for r in rows])
    sizes=np.abs(x)
    changed=(sizes[:,0:1]-sizes)>1e-8
    err=np.array([np.abs(np.abs(r['v'].sum(axis=0))-r['distance']) for r in rows])
    mv=np.array([(np.abs(r['v'])>=1e-8).sum(axis=0) for r in rows])
    full=np.array([r['tail']==0 and len(r['m'])>0 and np.all(r['m']) for r in rows])
    pressure=np.array([np.isfinite(r['p']).any() for r in rows])
    lengths=np.array([runs((np.abs(r['v'])<1e-8)&np.isfinite(r['p'])[:,None]) for r in rows])
    vector=lambda a:a.round(5).tolist()
    return dict(intervals=len(rows),ticks=len(x),pressureIntervals=int(pressure.sum()),
                validPressureTicks=sum(int(np.isfinite(r['p']).sum()) for r in rows),
                missingMotionTicks=sum(int((~r['m']).sum()) for r in rows),
                missingTailTicks=sum(r['tail'] for r in rows),
                allZero=tally((mv==0)&full[:,None]),movingTicks=tally(mv),
                changing=changing(rows),emptyIntervals=sum(int(len(r['p'])==0) for r in rows),
                longestZeroMedianSeconds=vector(np.median(.5*lengths,axis=0)),
                pressureAndZeroAtLeastTwoSeconds=tally(lengths>=4),
                changedIntervals=tally(np.array([(np.abs(r['v'][:,:1]-r['v'])>1e-8).any(axis=0)
                                                 for r in rows])),
                suppressedTicks=tally(changed),removedMetres=vector((sizes[:,:1]-sizes).sum(axis=0)),
                meanChordError=vector(err.mean(axis=0)),
                acquired3m=tally((err[:,:1]>3)&(err<=3)),lost3m=tally((err[:,:1]<=3)&(err>3)),
                acquired5m=tally((err[:,:1]>5)&(err<=5)),lost5m=tally((err[:,:1]<=5)&(err>5)),
                worseIntervals=tally(err>err[:,:1]+1e-7),
                improvedIntervals=tally(err<err[:,:1]-1e-7),
                sweep=events(rows,lambda r:r['scores'][:,:,0]),
                stable=events(rows,lambda r:r['scores'][:,:,1]),
                eitherMap=events(rows,lambda r:r['both'],True))


def evaluate(outputs):
    pinned=read(HERE/'lock.json')
    if pinned['methods']!=METHODS:
        raise ValueError('Different methods')
    groups=defaultdict(list)
    for (task,unit),values in outputs.items():
        ref=marks.labels(task,unit)
        ticks=np.floor((np.rint(ref[:,0]*1000)-round(ref[0,0]*1000))/500).astype(int)
        for i,h in enumerate(np.diff(ref[:,3])):
            key=('lift' if abs(h)>=2.5 else 'adjacent') if task=='AS5' else (
                {'AS4':'stairs','AS6':'cart'}.get(task,'walkAndOther'))
            a,b=map(int,ticks[i:i+2])
            p,status,f,up,down=(v[a:b] for v in values)
            if b<a:
                raise ValueError('Clock moved backward')
            groups[key].append(dict(truth=int(np.sign(h)) if key=='lift' else 0,
                distance=float(np.linalg.norm(ref[i+1,1:3]-ref[i,1:3])),tail=b-a-len(p),
                m=status,p=p,v=f[:,:,0]+1j*f[:,:,1],scores=f[:,:,2:].astype('i1'),
                both=np.bitwise_or(f[:,:,4].astype('i1'),f[:,:,5].astype('i1')),up=up,down=down))
    nonlift=[r for k,rows in groups.items() if k!='lift' for r in rows]
    lift=groups['lift']
    if len(lift)!=24 or len(nonlift)!=4124 or any(r['distance'] for r in lift):
        raise ValueError('Development survey changed')
    comparison={k:measures(rows) for k,rows in groups.items()}
    comparison['nonLift']=measures(nonlift)
    comparison['withPressure']=measures([r for r in lift if np.isfinite(r['p']).any()])
    comparison['up']=measures([r for r in lift if r['truth']==1])
    comparison['down']=measures([r for r in lift if r['truth']==-1])
    probe={}
    for j,station in enumerate(pinned['geometry']):
        probe[station['key']]={k:events(group,lambda r:r['scores'][:,:,2+j],True)
                               for k,group in (('lift',lift),('nonLift',nonlift))}
    synthetic={}
    for d in ('up','down'):
        synthetic[d]=dict(sweep=events(nonlift,lambda r:r[d][:,:,0]),
                          stable=events(nonlift,lambda r:r[d][:,:,1]))
    return dict(developmentOnly=True,independentTrial=False,fieldValidation=False,
                deployed=False,order=METHODS,scoring=play.digest(Path(__file__)),
                measured=comparison,syntheticOrigin=probe,
                syntheticPressureNonLift=synthetic)
