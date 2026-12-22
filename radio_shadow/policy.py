"""Half-second replay of a fixed correction model including the physical display cap."""
import numpy as np
from signal_sequence.control import follow
from . import features as f


def score(s,other,v,atlas,models):
    n=len(s)
    t=np.arange(n)
    raw=f.candidates(s,other,v,t,atlas)
    if not np.isfinite(s).all():
        raise ValueError('Missing control display')
    goals=f.xy(s)[:,None]+raw['delta']
    output={}
    for key in f.COLUMNS:
        ok=f.mask(raw,key)
        gain=np.full(ok.shape,-2.,dtype='f4')
        if ok.any():
            values=f.flatten(raw['data'],key)[ok]
            gain[ok]=models[key].predict(values)
        winner=gain.argmax(1)
        output[key+'_select']=winner
        output[key+'_point']=goals[t,winner]
        output[key+'_value']=gain[t,winner]
    col=f.NAMES.index('imu16')
    geom=raw['data']['survey'][:,col]
    output['rule_point']=goals[:,col]
    output['rule_accept']=(geom[:,0]<2.)&(geom[:,5]>3.)&raw['ok'][:,col]
    return output


def choose(s,v,d):
    if s.shape!=(len(v),3) or not len(v) or not np.isfinite(v).all() or not np.isfinite(s).all():
        raise ValueError('Invalid replay')
    views=dict(baseline=s)
    requests={}
    for key,method,threshold,repeated in (
            ('tracks','tracks',.20,True),('motion','motion',.20,True),('points','points',.20,True),
            ('permissive','tracks',.05,True),('strict','tracks',.4,True),
            ('instant','tracks',.2,False),('distance','rule',0.,False)):
        z=d[method+'_point']
        accepted=d['rule_accept'].copy() if method=='rule' else d[method+'_value']>=threshold
        if not np.isfinite(z).all() or z.shape!=v.shape or accepted.shape!=v.shape:
            raise ValueError('Proposal or decision missing')
        if repeated:
            old=accepted.copy()
            accepted[1:]&=old[:-1]&(abs(z[1:]-z[:-1]-v[1:])<=3.)
        accepted[0]=False
        accepted[1:]&=s[1:,2]==s[:-1,2]
        views[key]=follow(s,v,z,accepted,blend=.7,limit=8.,hold=4)
        requests[key]=accepted
    return views,requests
