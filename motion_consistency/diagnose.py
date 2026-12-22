"""Post-replay diagnostics. No marker clocks or positions enter the tracker."""
from collections import Counter
import json
import numpy as np
from tracking.train import xy
from .control import (pm,verified,path,load_control,manifest,get,HERE,OUT,score_walk,
                      summary,hashfile,ARMS,pos,read)


def split(start,motion,truth):
    """Replace one component at a time in a 2D displacement. Diagnostics only."""
    u=motion/np.maximum(1.e-10,abs(motion))
    v=truth/np.maximum(1.e-10,abs(truth))
    direction=abs(start+v*abs(motion)-truth)<=5.
    distance=(abs(start+u*abs(truth)-truth)<=5.)&(abs(motion)>.001)
    origin=abs(motion-truth)<=5.
    # Squared vector error equals radial squared plus angular squared.
    radial=abs(abs(motion)-abs(truth))
    angular=np.sqrt(np.maximum(0.,abs(motion-truth)**2-radial**2))
    return direction,distance,origin,angular,radial


def counts(y,d,w):
    i,q=pm.clock(d,y)
    r=xy(y[:1],d['origin'])[0]
    truth=np.r_[complex(*r),q]
    s=w['screen']
    x=pos(s)
    v=w['active']
    p=np.cumsum(v)
    error=x[i]-q
    prev=np.r_[0j,error[:-1]]
    passed=s[i,2]==y[1:,3]
    missed=passed&(abs(error)>5.)
    chord=np.diff(truth)
    same=y[1:,3]==y[:-1,3]
    observed=np.diff(np.r_[truth[0],x[i]])
    short=abs(chord)<5.
    carry=abs(prev)>5.
    ok=missed&same&~short
    result=Counter(xy_only=int(missed.sum()),floor=int((~passed).sum()),
        transfer=int((missed&~same).sum()),short=int((missed&same&short).sum()),
        long_same=int(ok.sum()),inherited=int((missed&carry).sum()),
        prior_floor_wrong=int((missed&np.r_[False,~passed[:-1]]).sum()))
    for label,motion in [('display',observed),('inertial',np.diff(np.r_[0j,p[i]]))]:
        a,b,c,angle,length=split(prev,motion,chord)
        for k,mask in [('direction_only',a&~b),('length_only',b&~a),('both_work',a&b),
                       ('neither',~a&~b),('origin',c),('already_far',carry),
                       ('angle_larger',angle>length),('length_larger',angle<=length),
                       ('no_movement',abs(motion)<.001),('already_within',abs(prev+motion-chord)<=5.),
                       ('was_far_and_origin',carry&c),('was_near_and_angle',~carry&(angle>length)),
                       ('was_near_and_length',~carry&(angle<=length))]:
            result[label+'_'+k]=int((mask&ok).sum())
    # What if we had ignored screen corrections for the last n seconds?
    floor=s[:,2]
    change=np.cumsum(np.r_[True,floor[1:]!=floor[:-1]])
    options=[]
    for t in (1,2,4,6,8,12,20,30):
        j=(i-t*2).clip(0)
        allow=(i>=t*2)&(change[j]==change[i])&passed
        z=x[j]+p[i]-p[j]
        better=abs(z-q)<=5.
        result[f'gain_{t}']=int((allow&better&missed).sum())
        result[f'loss_{t}']=int((allow&~better&~missed).sum())
        options.append(allow&better&missed)
    any_help=np.any(options,axis=0)
    result['some_lag']=int(any_help.sum())
    result['some_4s_plus']=int(np.any(options[2:],axis=0).sum())
    result['some_8s_plus']=int(np.any(options[4:],axis=0).sum())
    return result


def main():
    controls=load_control()
    sig=manifest()
    log=dict(source=hashfile(HERE/'diagnose.py'),modes={})
    for mode in ARMS:
        c=Counter()
        rows=[]
        for job in pm.jobs():
            w=verified(path(job,mode),controls)
            d=get(job,sig)
            rows.append(score_walk(job,d,dict(baseline=w['screen'])))
            with np.load(pm.source(job),allow_pickle=False) as a:
                y=a['POSI']
            c.update(counts(y,d,w))
        score=summary(rows)['baseline']
        ref=(read('joint')['scores']['fast'] if mode=='fast' else read('compare')['modes'][mode]['scores']['zone'])
        if (any(score[k]!=v for k,v in ref.items() if k!='vs_baseline') or
            c['xy_only']!=score['wrong_xy_only'] or c['xy_only']!=c['short']+c['transfer']+c['long_same']):
            raise ValueError('Not comparable to prior published result')
        print(mode,dict(c))
        log['modes'][mode]=dict(failures=c,score=score)
    (OUT/'audit.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    main()
