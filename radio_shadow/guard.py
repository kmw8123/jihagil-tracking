"""Use estimated floor age and recent independent scoring paths to defer a shift."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from magnetic_visits.motion import offset
from . import evaluate,policy,predict,streams as st

b=st.b
KEYS=('full_landmark','full_quality','full_route','full_score')


def evidence(s,v,d):
    z=d['tracks_point']
    x=b.xy(s)
    n=len(v)
    if not n or any(d[k].shape!=v.shape or not np.isfinite(d[k]).all() for k in (*KEYS,'tracks_point','tracks_value')):
        raise ValueError('Invalid candidate input')
    i=np.arange(n)
    start=b.before(s[:,2])
    v0=v.cumsum()
    t=i[:,None]-np.arange(0,9)
    valid=t>=start[:,None]
    t=t.clip(0)
    shift=v0[:,None]-v0[t]
    supports={}
    for name,k,score in (('landmark','full_landmark','full_quality'),('route','full_route','full_score')):
        loc=d[k][t]+shift
        strong=(d[score][t]>=.6)&valid
        alt=abs(z[:,None]-loc)<=3.
        old=abs(x[:,None]-loc)<=3.
        supports[name]=(strong&alt).any(1)
        supports[name+'_veto']=(strong&old&~alt).any(1)
    gain=d['tracks_value']
    recent=np.r_[False,(abs(z[1:]-z[:-1]-v[1:])<=3.)]
    confirmed=np.minimum(gain,np.r_[-2.,gain[:-1]])
    settled=(i-start>=30)
    speed=abs(x-x[np.maximum(i-6,start)])<=5.
    return dict(**supports,settled=settled,speed=speed,confirmed=confirmed,
                stable=recent&(i>start),goal=z)


def accept(a):
    direct=a['stable']&(a['confirmed']>=.20)
    low=a['stable']&(a['confirmed']>=.05)
    mature=a['settled']
    slow=a['speed']
    support=a['landmark']|a['route']
    clear=~(a['landmark_veto']|a['route_veto'])
    return dict(tracks=direct,age=direct&mature,signal=direct&support,combined=direct&mature&support,
                veto=direct&mature&clear,speed=direct&mature&slow,loose=low&mature&support)


def choose(s,v,d):
    a=evidence(s,v,d)
    masks=accept(a)
    views={'baseline':s}
    for name,mask in masks.items():
        views[name]=policy.follow(s,v,a['goal'],mask,blend=.7,limit=8.,hold=4)
    views['smooth']=offset(s,views['combined'])
    masks['smooth']=masks['combined']
    return views,masks


def source():
    return evaluate.version()|st.code('GUARD.md','guard.py','metrics.json','../magnetic_visits/motion.py')


def main():
    src=source()
    files=predict.frozen()
    raw=st.ready()
    def load(job):
        w=st.get(job,raw)
        d=predict.get(job,files)
        return {k:w[k] for k in KEYS}|{k:d[k] for k in ('tracks_point','tracks_value')}
    data=evaluate.run(load,choose)
    if src!=source() or files!=predict.frozen() or raw!=st.ready():
        raise ValueError('Inputs changed')
    for key in ('scores','motion','requests'):
        if data[key]['tracks']!=st.jsonfile(st.HERE/'metrics.json')[key]['tracks']:
            raise ValueError('Unpaired primary arm')
    st.dump(st.HERE/'guard.json',dict(source=src,**data))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
