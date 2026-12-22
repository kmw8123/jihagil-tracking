"""Research replay from handheld measurement logs. No route, goal or timed truth input."""
import argparse
import csv
from pathlib import Path
from collections import deque
import numpy as np
from tracking.motion import encode
from tracking.source import ROOT
from stationmap import load_station
from station_context import load_links
from station_context.new_lift import LiftContext
from recorder.bridge import load_signals
from multifloor_heading.track import channels,locate
from multifloor_heading.replay import labels,forest
from joint_eval.tables import FIELDS,FACILITIES
from floorflow.v3 import infer

def decode(z):
    if z<0:return None,None
    return FACILITIES[(z+1)//2],('level' if z==0 else 'up' if z%2 else 'down')

def fuse(links,start_level,t,path,heights,codes):
    """Only an actual crossing identifies the map's destination floor.

    Classification is supporting evidence, never an instruction to add a floor.
    Keep the last level while a connector is active. Gaps and ambiguous decisions
    have unknown outputs. Reacquire from a stable height only outside a connector.
    """
    ctx=LiftContext(links,start_level)
    levels={e.target for e in links}|{e.source for e in links}
    recent=deque(maxlen=16)
    last=None
    stable=0
    block=-1
    blocked_ride=False
    for when,point,h,z in zip(t,path,heights,codes,strict=True):
        x,y,sensor=point
        kind,direction=decode(int(z))
        have_h=h is not None and np.isfinite(h)
        if np.isfinite(sensor) and sensor==last:stable+=1
        else:stable=1
        last=sensor
        recent.append((kind,direction))
        state=ctx.step(when,x,y,relative_height_m=h)
        if state.phase=='unknown':
            stable=0
            recent.clear()
            yield None,None,None
            continue
        # Without a relative altitude, horizontal evidence in a lift cannot
        # distinguish the floors. A lone noisy classification is insufficient.
        if not have_h and sum(k=='elevator' for k,_ in recent)>=4:
            if any(e.kind=='elevator' and e.source==ctx.level and
                   np.linalg.norm(e.xyz[0,:2]-[x,y])<=3. for e in links):
                blocked_ride=True
        if state.phase=='ambiguous':
            blocked_ride=True
        if state.changed:
            kind,direction=state.kind,state.direction
            blocked_ride=False
            block=when+8.
            recent.clear()
        elif state.phase=='idle' and have_h and stable>=16 and when>block and sensor in levels:
            # A stable pressure fix can recover from a missed mapped crossing.
            if int(sensor)!=ctx.level:ctx=LiftContext(links,int(sensor))
            blocked_ride=False
        if state.phase in ('moving','landing') and state.kind=='elevator':
            yield None,kind,direction
        elif blocked_ride:
            yield None,kind,direction
        else:
            yield ctx.level,kind,direction

def replay(raw,geo,links,start,clf,trip,lag_ms):
    if not isinstance(lag_ms,int) or lag_ms<0:raise ValueError('Non-negative simulated lag required')
    if not trip or trip.strip()!=trip:raise ValueError('Trip ID')
    sensors={k:raw[k] for k in ('ACCE','GYRO','PRES','GNSS')}
    obs=encode(sensors,start[0])
    a=raw.get('AHRS',np.empty((0,4)))
    d=channels(sensors,obs,start,geo,a)
    d['floor']=infer(sensors,obs,start,geo,a)
    path=locate(d,geo,conf=.4,learned=False)
    modes=labels(sensors,obs['t'],clf)
    h=-8434.5*np.log(obs['p'][1:]/1000.)
    if not np.isfinite(obs['p'][0]):h[:]=np.nan
    rows=fuse(links,int(start[3]),obs['t'],path,h,modes)
    for when,point,(floor,kind,direction) in zip(obs['t'],path,rows,strict=True):
        ns=round(float(when)*1e9)
        ok=np.isfinite(point).all()
        yield dict(trip=trip,t_ns=ns,available_ns=ns+lag_ms*1_000_000,
            x_m=float(point[0]) if ok else None,y_m=float(point[1]) if ok else None,
            floor=floor,facility=kind,direction=direction)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('app','station','start-node','trip','recording','out'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--lag-ms',type=int,required=True)
    p.add_argument('--start-s',type=float,required=True)
    a=p.parse_args()
    dest=Path(a.out).resolve()
    if dest.is_relative_to(ROOT) or dest.suffix.lower()!='.csv':raise ValueError('Use an external CSV')
    station=load_station(a.app,a.station)
    origin=station.reference(a.start_node,t_s=a.start_s)
    raw=load_signals(a.recording,include_rotation=True)
    rows=list(replay(raw,station.geo,load_links(a.app,a.station),origin,forest(),a.trip,a.lag_ms))
    with dest.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS['predictions'])
        w.writeheader()
        w.writerows(rows)
    print('Offline rows',len(rows),'unresolved floor',sum(e['floor'] is None for e in rows))

if __name__=='__main__':main()
