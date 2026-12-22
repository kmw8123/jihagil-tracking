"""Survey reconstruction. Every path here uses both known endpoints, never the hidden mark."""
import numpy as np


def motion(o, raw, rotation, start, net):
    """Indoor24 speed plus two label-independent yaw integrations."""
    from tracking.attitude import propagate
    from indoor24.train import speed
    from compass.features import observe
    from scipy.signal import lfilter
    turn = propagate(raw, start, o['t'])
    angle = np.cumsum(turn)-.5*turn
    gyro = np.exp(1j*angle)
    x, hd, confidence = observe(rotation, dict(o,turn=turn))
    relative = lfilter([.018], [1.,-.982], hd*gyro.conj()*confidence)
    good = (confidence>.1)&(x[:,-1]>.1)
    direct = np.where(good,hd,gyro*np.exp(1j*np.angle(relative)))
    step = .5*speed(o['X'],net)*o['valid']
    return dict(t=o['t'],gyro=step*gyro,direct=step*direct,p=o['p'][1:],valid=o['valid'],
                x=o['X'][:,:86],relative=gyro,absolute=direct)


def integral(v):
    return np.cumsum(np.r_[0j,v])


def normalize(z,truth,progress):
    # Near-zero chords cannot determine scale or rotation. Reject them in all filters.
    if abs(z[-1])<1.e-3:
        return truth*progress,np.inf
    ratio = truth/z[-1]
    return ratio*z,abs(ratio)


def span(d, lo, hi, first, last, level):
    """The entire time series is drawn *before* any scoring index is selected."""
    t = d['t']
    if not hi > lo or not np.isfinite([first,last,lo,hi,level]).all():
        raise ValueError('Invalid endpoints')
    a,b = t.searchsorted([lo,hi],side='right')
    if a>=b:raise ValueError('No observation')
    sl=slice(a,b)
    times=t[sl]
    inner=(times>lo+10.)&(times<hi-10.)
    duration=hi-lo
    truth=last-first
    z=integral(d['direct'][sl])[1:]
    g=integral(d['gyro'][sl])[1:]
    length=np.cumsum(abs(d['direct'][sl]))
    frac=(times-lo)/duration
    progress=length/length[-1] if length[-1]>.01 else frac
    direct,s1=normalize(z,truth,progress)
    gyro,s2=normalize(g,truth,progress)
    candidates=dict(line=truth*frac,walk=truth*progress,direct=direct,gyro=gyro,
                    mean=(direct+gyro)*.5)
    ok=(duration>=24.)&(duration<=90.)&(abs(truth)>=6.)
    p=d['p'][sl]
    baro=np.isfinite(p)&(p>0.)
    enough=baro.mean()>=.8
    swing=np.ptp(np.percentile(-8434.5*np.log(p[baro]),[5,95])) if enough else np.nan
    usable=ok and (not enough or swing<=2.) and d['valid'][sl].mean()>=.95
    delta=abs(direct-gyro)
    gates={}
    for key,low,high,limit in [('strict',.8,1.25,3.),('relaxed',.65,1.50,5.)]:
        gates[key]=inner & usable & (min(s1,s2)>=low) & (max(s1,s2)<=high) & (delta<=limit)
    if 'external_step' in d:
        speed=d['external_step'][sl]
        total=np.cumsum(speed)
        w=total/total[-1] if total[-1]>.01 else frac
        head=d['absolute'][sl]
        rel=d['relative'][sl]
        # Use the pair of endpoint windows to estimate slow drift of the relative yaw.
        offset=head*rel.conj()
        start,finish=offset[:10].mean(),offset[-10:].mean()
        slope=np.angle(finish*start.conj()).clip(-.8,.8) if min(abs(start),abs(finish))>.5 else 0.
        drift=rel*np.exp(1j*slope*frac)
        base=integral(speed*head)[1:]
        x,scale=normalize(base,truth,w)
        y,speed_ratio=normalize(integral(speed*rel)[1:],truth,w)
        ztrend,_=normalize(integral(speed*drift)[1:],truth,w)
        candidates.update(cross=x,relative=y,trend=ztrend,blend=(x+ztrend)*.5)
        anchor=truth/base[-1] if abs(base[-1])>=6. else 0j
        anchor_ok=(.80<=abs(anchor)<=1.25 and abs(np.angle(anchor))<=np.pi/10 and
                   abs(base[-1]-truth)<=max(5.,.30*abs(base[-1])))
        gates['cross']=inner & usable & anchor_ok & (abs((anchor-1.)*base)<=7.)
        gates['agree']=gates['cross'] & (abs(x-ztrend)<=3.) & (.80<=speed_ratio<=1.25)
        gates['tight']=gates['agree'] & (abs(x-direct)<=2.) & (abs(x-y)<=2.)
        gates['extended']=(inner & usable & (.65<=scale<=1.50) & (.65<=speed_ratio<=1.50)
                           & (abs(x-ztrend)<=3.) & (abs(x-direct)<=3.))
    if 'legacy' in d:
        v=integral(d['legacy'][sl])[1:]
        ratio=truth/v[-1] if abs(v[-1])>=1.e-3 else 0j
        prior=d['prior'][sl]
        known=np.isfinite(prior).all() and np.all(prior[:,2]==level)
        gate=(ok and known and abs(v[-1])>=6. and abs(truth-v[-1])<=max(5.,.30*abs(v[-1]))
              and .80<=abs(ratio)<=1.25 and abs(np.angle(ratio))<=np.pi/10)
        gates['legacy']=inner & gate & (abs((ratio-1.)*v)<=7.)
        candidates['legacy']=ratio*v if abs(v[-1])>=1.e-3 else truth*progress
        gates['confirmed']=gates['legacy']&gates['strict']
        if 'external_step' in d:
            gates['combined']=gates['legacy']&gates['cross']&(abs(candidates['legacy']-x)<=2.)
    return dict(i=np.arange(a,b),inner=inner, paths={k:first+v for k,v in candidates.items()},
                gates=gates,known_pressure=enough, span_s=duration,span_m=abs(truth),
                efficiency=abs(z[-1])/max(length[-1],1.e-5), baro_ok=not enough or swing<=2.,
                available=usable)
