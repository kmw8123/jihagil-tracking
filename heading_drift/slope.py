"""Summarize the gyro versus attitude change. No marker after initialization is read."""
from .run import read_local,encode,verify,HERE
from compass.features import observe
from tracking.attitude import propagate
import numpy as np

def slope(raw,start):
    r={k:raw[k] for k in ('ACCE','GYRO','GNSS','PRES')}
    o=encode(r,start)
    t=o['t']
    turn=propagate(r,start,t)
    gyro=np.exp(1j*(np.cumsum(turn)-.5*turn))
    _,hd,confidence=observe(raw['AHRS'],dict(o,turn=turn))
    angle=np.unwrap(np.angle(hd*gyro.conj()))
    good=(confidence>.1)&o['valid']
    return np.polyfit(t[good]-start,np.rad2deg(angle[good]),1)[0]

if __name__=='__main__':
    report={}
    for part in ('train','validation'):
        values=[]
        for _,raw in read_local(part):
            y=raw.pop('POSI')
            values.append(slope(raw,y[0,0]))
        report[part]=dict(records=len(values),deg_per_s=[round(float(v),4)
                         for v in np.percentile(values,[0,25,50,75,100])])
    print(report)
    verify(HERE/'slope.json',report)
