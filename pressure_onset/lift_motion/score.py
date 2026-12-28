"""Pairing and markers are post-hoc summaries. Nothing is fed back into the JS model."""
from collections import Counter, defaultdict
import json
import numpy as np
from perfloc_track import marks
from perfloc_source.height import spans
from .play import digest, HERE, store


def runs(rows):
    signs = []
    for i,r in enumerate(rows):
        if not r[5]:
            continue
        if not signs or signs[-1][0]!=r[5]:
            signs.append([r[5],i,i])
        else:
            signs[-1][-1]=i
    return signs


def summarize(rows):
    data = [r[6] for r in rows if r[6] is not None]
    distances = [float(np.hypot(*r[2:4])) for r in rows]
    n = len(rows)
    moving = sum(r[1]=='moving' for r in rows)
    return dict(ticks=n,moving=moving,stopped=sum(r[1]=='stopped' for r in rows),
        missing=sum(r[1]=='missing' for r in rows),axisValid=len(data),
        quiet=sum(r[4] for r in rows),signed=sum(bool(r[5]) for r in rows),
        pathM=round(sum(distances),4),
        medianMovingMps=round(2*float(np.median([d for d in distances if d>0])),4)
           if any(distances) else None,
        medianAxis=np.round(np.median(np.abs(data),axis=0),4).tolist() if data else None)


def count(blocks):
    groups = defaultdict(list)
    details = Counter(total=0,up=0,down=0,upRight=0,downRight=0,right=0,wrong=0,noPair=0,
                      extraReversals=0,anySignal=0,anyMoving=0,firstBothMoving=0)
    offsets = []
    for d,xy,rows in blocks:
        signs = runs(rows)
        details.update(total=1,up=int(d>0),down=int(d<0),anySignal=int(bool(signs)),
                anyMoving=int(any(r[1]=='moving' for r in rows)),
                extraReversals=int(len(signs)>2))
        if len(signs)<2:
            details['noPair']+=1
        else:
            direction = signs[0][0]
            details['right' if direction==d else 'wrong']+=1
            if direction==d:
                details['upRight' if d>0 else 'downRight']+=1
            _,i,k = signs[0]
            _,j,l = signs[1]
            details['firstBothMoving']+=int(rows[i][1]==rows[j][1]=='moving')
            groups['between'].extend(rows[k+1:j])
            groups['bothPhases'].extend(rows[i:l+1])
            groups['firstPulse'].extend(r for r in rows[i:k+1] if r[5])
            groups['secondPulse'].extend(r for r in rows[j:l+1] if r[5])
        groups['all'].extend(rows)
        groups['pulse'].extend(r for r in rows if r[5])
        groups['quietNoPulse'].extend(r for r in rows if r[4] and not r[5])
        groups['other'].extend(r for r in rows if not r[4])
        net = abs(sum(complex(*r[2:4]) for r in rows))
        walked = sum(np.hypot(*r[2:4]) for r in rows)
        offsets.append([xy,net,abs(net-xy),walked])
    assert details['total']==details['right']+details['wrong']+details['noPair']
    a = np.array(offsets)
    return dict(summary=details,medianMetres=np.round(np.median(a,axis=0),4).tolist(),
        maxMetres=np.round(a.max(axis=0),4).tolist(),
        discrepancyOver3=int(sum(a[:,2]>3)),discrepancyOver5=int(sum(a[:,2]>5)),
        ticks={k:summarize(v) for k,v in groups.items()})


def collect(rows,labels):
    t = np.array([r[0] for r in rows])
    assert np.array_equal(t,np.arange(1,len(rows)+1)*.5)
    elapsed = (np.rint(labels[:,0]*1000)-round(labels[0,0]*1000))/1000
    end = t.searchsorted(elapsed, side='right')
    h = labels[:,3]
    def region(i,j):
        return int(np.sign(h[j]-h[i])),np.linalg.norm(labels[i,1:3]-labels[j,1:3]),rows[end[i]:end[j]]
    out = dict(net=[region(i,j) for i,j in zip(*spans(h),strict=True)],
        vertical=[],flat=[],other=[])
    for i,dh in enumerate(np.diff(h)):
        key='flat' if abs(dh)<=.4 else 'vertical' if abs(dh)>=2.5 else 'other'
        _,xy,part = region(i,i+1)
        out[key].append((int(np.sign(dh)) if key=='vertical' else 0,xy,part))
    return out


def report(cases,seal):
    pin = digest(HERE/'score.py')
    assert seal==json.loads((HERE/'lock.json').read_text('utf8'))
    merged = defaultdict(list)
    for device,rows in cases.items():
        labels = marks.labels('AS5',device)
        for name,blocks in collect(rows,labels).items():
            merged[name].extend(blocks)
    assert len(merged['net'])==24
    results = {k:count(v) for k,v in merged.items() if v}
    assert pin==digest(HERE/'score.py')
    store(HERE/'report.json',dict(lock=digest(HERE/'lock.json'),score=pin,developmentOnly=True,
         independentTest=False,fieldVerified=False,deployed=False,results=results))
    for key,section in results.items():
        print(key,section['summary'],section['medianMetres'],section['ticks']['pulse'])
