"""Causal relative-utility selector. All positions use local metres, half-second ticks.

The current screen, the internal target, and past scans are separate sources.
Neither the reference point times nor current or future labels are inputs.
"""
import numpy as np

HISTORY=32
MIN_OFFSET=.5
STEP=1.5
LIMIT=10.


def recent(w):
    """Project distinct Wi-Fi callbacks and recent internal targets to now."""
    v=w['active']
    if not np.isfinite(v).all():
        raise ValueError('Nonfinite motion')
    screen=w['screen']
    s=screen[:,0]+1j*screen[:,1]
    f=screen[:,2]
    raw=w['fix']
    goal=w['goal']
    n=len(v)
    if not n:
        raise ValueError('Empty walk')
    t=np.arange(n)
    ok=(f==w['level'])&np.isfinite(screen).all(1)&np.isfinite(goal)&~w['take']
    reset=~ok | np.r_[True,(f[1:]!=f[:-1]) | ~ok[:-1]]
    start=np.maximum.accumulate(np.where(reset,t,0))
    j=t[:,None]-np.arange(HISTORY)
    valid=(j>=start[:,None])&ok[:,None]
    j=j.clip(0)
    age=(t[:,None]-j)*.5
    travel=np.cumsum(v)
    move=travel[:,None]-travel[j]
    radio=(raw[:,0]==f)&np.isfinite(raw).all(1)&(raw[:,3]>0.)
    keep=valid&radio[j]
    points=np.where(keep,raw[j,1]+1j*raw[j,2]+move,0j)
    strength=np.where(keep,raw[j,3].clip(0.,1.),0.)
    weight=keep*np.exp(-age/6.)*(.2+strength)
    mass=weight.sum(1)
    age_fix=np.where(keep,age,20.).min(1)
    pos=np.where(valid,goal[j]+move,0j)
    wg=valid*np.exp(-age/3.)
    safe=np.where(ok,s,0j)
    goal=np.where(ok,goal,safe)
    # A past fix is never a second measurement on a later tick.
    return dict(ok=ok,base=safe,goal=goal,fix=points,weight=weight,total=mass,
                count=keep.sum(1),age=age_fix,history=pos,wg=wg,move=move,
                valid=valid,strength=strength,vel=v)


def consensus(r):
    """Most supported of the last six callback positions, with a local weighted mean."""
    x,w=r['fix'],r['weight']
    # The columns are newest first. Zero weight means no observation here.
    idx=np.argsort(w<=0,axis=1,kind='stable')[:,:6]
    z=np.take_along_axis(x,idx,axis=1)
    p=np.take_along_axis(w,idx,axis=1)
    support=np.exp(-.5*(abs(z[:,:,None]-x[:,None])/3.)**2)*w[:,None]
    k=np.where(p>0,support.sum(2),-1.).argmax(1)
    a=support[np.arange(len(z)),k]
    return (x*a).sum(1)/a.sum(1).clip(1.e-8)


def support(points,weight,q):
    # Remove floating-point boundary noise after a map rotation or translation.
    # This quantisation only affects inputs to the model. Scoring uses raw metres.
    d=np.round(abs(points-q[:,None]),8)
    s=weight.sum(1).clip(1.e-8)
    soft=np.exp(-.5*(d/3.)**2)
    return np.column_stack([(weight*soft).sum(1)/s,
                (weight*(d<=5.)).sum(1)/s,(weight*(d<=2.)).sum(1)/s,
                (weight*d.clip(0.,20.)).sum(1)/s,
                ((d<=4.)&(weight>0)).sum(1)])


def evidence(r,z):
    return np.column_stack([support(r['fix'],r['weight'],z),
                support(r['history'],r['wg'],z),
                abs(z-r['goal']),abs(z-r['base'])])


def features(w):
    r=recent(w)
    base=r['base']
    goal=r['goal']
    peak=consensus(r)
    fresh=(r['age']<=5.)&(r['count']>=2)
    z=np.where(fresh,peak,base)
    delta=np.stack((goal-base,z-base,(goal+z)*.5-base),axis=1)
    # Evaluate what we can actually command, not an unbounded teleport.
    a=base[:,None]+delta*np.minimum(1.,LIMIT/np.maximum(.01,abs(delta)))
    ok=(r['ok']&fresh)[:,None]&(np.round(abs(delta),8)>=MIN_OFFSET)
    hx=r['history']
    prev=r['valid']
    ea=evidence(r,base)
    context=[r['count'],r['age'],r['total'],r['strength'].max(1),
             abs(goal-base),abs(z-base),abs(goal-z),abs(r['vel']),prev.sum(1)]
    for lag in (2,6,12,24):
        context.extend([np.where(prev[:,lag],abs(hx[:,lag]-goal),0.),
                        np.where(prev[:,lag],abs(hx[:,lag]-base),0.),
                        np.where(prev[:,lag],abs(r['move'][:,lag]),0.)])
    shared=np.column_stack(context)
    out=[]
    for q in a.T:
        b=evidence(r,q)
        out.append(np.column_stack((shared,ea,b,b-ea,abs(q-z))))
    x=np.stack(out,1)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite features')
    return a,ok,np.round(x,7)


def utility(distance):
    return .75*(distance<=5.)+.20*(distance<=3.)+.05*np.exp(-distance/5.)


def label(base,actions,truth):
    return utility(abs(actions-truth[:,None]))-utility(abs(base-truth))[:,None]


def decide(w,models):
    a,mask,x=features(w)
    gain=np.full(mask.shape,-np.inf)
    if mask.any():
        gain[mask]=np.mean([m.predict(x[mask]) for m in models],axis=0)
    k=gain.argmax(1)
    i=np.arange(len(k))
    return a[i,k],gain[i,k]


def render(screen,choice,score,policy='balanced'):
    """Stream correction relative to immutable baseline. Never override a floor."""
    if policy not in ('balanced','cautious','open'):
        raise ValueError('Unknown policy')
    out=screen.copy()
    base=screen[:,0]+1j*screen[:,1]
    position=None
    for i,(s,z,g) in enumerate(zip(base,choice,score,strict=True)):
        if not np.isfinite(screen[i]).all():
            position=None
            continue
        threshold={'balanced':.08,'cautious':.20,'open':0.}[policy]
        fraction=min(1.,max(0.,(g-threshold)/.25))
        aim=s+fraction*(z-s)
        if position is None:
            position=s
        else:
            step=aim-position
            position+=step*min(1.,STEP/max(.01,abs(step)))
        out[i,:2]=position.real,position.imag
    return out
