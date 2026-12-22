"""Development-only relative-height diagnostics. Does not infer actual storey names."""
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import numpy as np
from tracking.motion import median_pressure
from . import sensors,reference


def dot_reader(f):
    """Decode checkpoint number and time on scoring side only."""
    while tag:=f.read(1):
        raw = sensors._read(f,sensors._varint(f,tag))
        g=BytesIO(raw)
        fields={}
        while first:=g.read(1):
            field=sensors._varint(g,first)
            if field not in (8,16) or field in fields:
                raise ValueError('Unexpected DotReading')
            fields[field]=sensors._varint(g,g.read(1))
        yield fields[8],fields[16]


def pressure(events):
    # No use of previous checkpoint ID, duration, GT, floor, task or phone identity.
    rows=[]
    for e in events:
        if e.sensor_type==6:
            if e.values[0]<=0.:
                raise ValueError('Nonpositive pressure')
            rows.append((e.receipt_ms,e.values[0]))
    return np.array(rows,float).reshape(-1,2)


def predict(p,t0):
    if not len(p):
        return np.empty(0),np.empty(0)
    if (np.diff(p[:,0])<0).any():
        raise ValueError('Inverted receipt clock')
    a=p.copy()
    a[:,0]=(p[:,0]-t0)*.001
    # An emitted tick is never filled in retrospect. At most half a second after a packet.
    t=.5*np.arange(1,int(np.floor(a[-1,0]*2))+2)
    values=median_pressure(a,t)
    first=np.flatnonzero(np.isfinite(values))
    if not len(first):
        return t,values
    return t,-8434.5*np.log(values/values[first[0]])


def spans(h,minimum=2.5):
    """Disjoint segments with a measured net change of at least 2.5 m."""
    start=0
    out=[]
    for i in range(1,len(h)):
        if abs(h[i]-h[start])>=minimum:
            out.append((start,i))
            start=i
    return np.array(out,dtype=int).reshape(-1,2).T


def score(t,z,events,h):
    dt=(events-events[0])*.001
    if (np.diff(events)<0).any() or len(h)!=len(events):
        raise ValueError('Reference sequence')
    loc=np.searchsorted(t,dt,side='right')-1
    shown=np.full(len(events),np.nan)
    valid=loc>=0
    valid[valid] &= dt[valid]-t[loc[valid]]<=.501
    shown[valid]=z[loc[valid]]
    if len(z):
        shown[0]=0.
    err=abs(shown[1:]-(h[1:]-h[0]))
    finite=err[np.isfinite(err)]
    a,b=spans(h)
    change=h[b]-h[a]
    pred=shown[b]-shown[a]
    ok=(abs(pred)>=1.)&(np.sign(pred)==np.sign(change))
    return dict(references=len(err),missing=int(len(err)-len(finite)),
                within_1m=int((err<=1.).sum()),within_1_5m=int((err<=1.5).sum()),
                median_m=round(float(np.median(finite)),3) if len(finite) else None,
                p90_m=round(float(np.percentile(finite,90)),3) if len(finite) else None,
                segments=len(a),up=int((change>0).sum()),down=int((change<0).sum()),
                right_up=int((ok&(change>0)).sum()),right_down=int((ok&(change<0)).sum()),
                right_direction=int(ok.sum()),within_1m_change=int((abs(pred-change)<=1.).sum()))


def evaluate(z,task):
    if task not in ('AS4','AS5'):
        raise ValueError('This analysis is for two specified development recordings only')
    files=[k for k in z.namelist() if k.startswith('Four_Phones/'+task+'/')]
    table,=[k for k in files if k.endswith('.csv')]
    output={}
    for name in files:
        if 'Sensors' not in name or not name.endswith('.pbs'):
            continue
        with z.open(name.replace('Sensors','Dots')) as f:
            initial=next(dot_reader(f))[1]
        with z.open(name) as f:
            p=pressure(sensors.iter_events(f))
        t,disp=predict(p,initial)
        cut=len(p)//2
        a,b=predict(p[:cut],initial)
        if cut:
            n=np.count_nonzero(a<=(p[cut-1,0]-initial)*.001)
            np.testing.assert_array_equal(a[:n],t[:n])
            np.testing.assert_allclose(b[:n],disp[:n],rtol=0.,atol=1.e-8,equal_nan=True)
        with z.open(name.replace('Sensors','Dots')) as f:
            labels=np.array(list(dot_reader(f)))
        rows=list(csv.reader(StringIO(z.read(table).decode('utf-8-sig'))))[1:]
        ids=np.array([int(row[0]) for row in rows])
        np.testing.assert_array_equal(labels[:,0],ids)
        h=np.array([float(row[-1]) for row in rows])
        key=name.split('/')[2]
        output[key]=dict(pressure=len(p),**score(t,disp,labels[:,1],h))
        print(task,key,output[key],flush=True)
    if len(output)!=4:
        raise ValueError('Expected four simultaneous phones')
    return output


def main():
    with reference.archive() as z:
        out={key:evaluate(z,key) for key in ('AS4','AS5')}
    dest=Path(__file__).with_name('height.json')
    dest.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    main()
