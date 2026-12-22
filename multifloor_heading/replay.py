"""Sensor-only, causal offline replay. The requested latency is simulated, not measured."""
import argparse
import csv
from pathlib import Path
import numpy as np
from tracking.source import ROOT
from tracking.motion import encode
from stationmap import load_station
from recorder.bridge import load_signals
from .track import channels, locate
from joint_eval.tables import FIELDS, FACILITIES

def forest():
    # No pickle from a data or model download. Rebuild with the original training folds.
    from vertical_modes.experiment import train_one,load
    return train_one(load('train'),load('advio'),'forest')

def labels(raw,t,clf):
    from vertical_modes.prepare import features
    rows=[]
    def window(a,end):
        l,r=np.searchsorted(a[:,0],[end-8.,end],side='right')
        return a[l:r]
    for end in t:
        rows.append(features(*(window(raw[k],end) for k in ('ACCE','GYRO','PRES'))))
    x=np.array(rows)
    prob=clf.predict_proba(x)
    best=np.argmax(prob,axis=1)
    labels=clf.classes_[best].astype(int)
    labels[(x[:,0]==0)|(prob.max(1)<.50)]=-1
    return labels

def replay(raw,geo,start,clf,trip,lag_ms):
    """One row every 0.5 s. Input times are receipt times on the recorder clock."""
    if not isinstance(lag_ms,int) or lag_ms<0:raise ValueError('Non-negative simulated lag required')
    if not trip or trip.strip()!=trip:raise ValueError('Trip ID')
    sensors={k:raw[k] for k in ('ACCE','GYRO','PRES','GNSS')}
    o=encode(sensors,start[0])
    a=raw.get('AHRS',np.empty((0,4)))
    d=channels(sensors,o,start,geo,a)
    # Keep the validated IPIN speed head on changing floors. A missing compass
    # signal leaves all initial bearings open, with no artificial north prior.
    path=locate(d,geo,conf=.4,learned=False)
    c=labels(sensors,o['t'],clf)
    for i,(t,p,z) in enumerate(zip(o['t'],path,c)):
        ns=round(float(t)*1e9)
        ok=np.isfinite(p).all() and o['valid'][i]
        if not ok:z=-1
        yield dict(trip=trip,t_ns=ns,available_ns=ns+lag_ms*1_000_000,
           x_m=float(p[0]) if ok else None,y_m=float(p[1]) if ok else None,
           floor=int(p[2]) if ok else None,facility=FACILITIES[(z+1)//2] if z>=0 else None,
           direction=None if z<0 else ('level' if z==0 else 'up' if z%2 else 'down'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('app','station','start-node','trip','recording','out'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--lag-ms',type=int,required=True)
    p.add_argument('--start-s',type=float,required=True)
    a=p.parse_args()
    path=Path(a.out).resolve()
    if path.is_relative_to(ROOT) or path.suffix.lower()!='.csv':raise ValueError('Use an external CSV')
    station=load_station(a.app,a.station)
    origin=station.reference(a.start_node,t_s=a.start_s)
    raw=load_signals(a.recording,include_rotation=True)
    rows=list(replay(raw,station.geo,origin,forest(),a.trip,a.lag_ms))
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS['predictions'])
        w.writeheader()
        w.writerows(rows)
    print('Offline rows',len(rows),'simulated lag ms',a.lag_ms)

if __name__=='__main__':main()
