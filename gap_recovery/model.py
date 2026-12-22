"""Transport previous position hypotheses to the current tick before display."""
import numpy as np

KEYS = ('prior','history','radio','heading','conservative')


def reliability(points,prob,level,z):
    if prob.shape!=(len(z),len(points)) or points.shape!=(len(points),3):
        raise ValueError('Grid size mismatch')
    if not np.isfinite(prob).all() or np.any(prob<0):
        raise ValueError('Bad probability')
    xy = points[:,0]+1j*points[:,1]
    valid = np.isfinite(z)
    radius = abs(np.where(valid,z,0.)[:,None]-xy[None,:])
    score = np.sum(prob*(points[:,2]==level[:,None])*np.exp(-.5*(radius/4.)**2),axis=1)
    return np.where(valid,score.clip(0.,1.),0.)


def direction(z,cum,quality,start):
    # Estimate a signed heading correction from five-second chords. Reject jumps,
    # nearly stationary chords, and turns inconsistent with the measured movement.
    i = np.arange(len(z))
    j = (i-10).clip(0)
    move = cum-cum[j]
    chord = z-z[j]
    cross = chord*move.conj()
    angle = np.angle(cross)
    valid = ((i-10>=start)&(abs(move)>=3.)&(abs(angle)<=np.pi/4)
             &(abs(chord)>.6*abs(move))&(abs(chord)<1.5*abs(move)))
    weight = np.where(valid,np.sqrt(quality*quality[j]),0.)
    terms = np.cumsum(np.vstack((np.zeros((1,2)),np.c_[angle*weight,weight])),axis=0)
    weighted,mass = (terms[i+1]-terms[np.maximum(i-39,start+10).clip(max=i+1)]).T
    return .5*weighted/(1.+mass)


def center(projected,weights,dist):
    # Density consensus first, then locally weighted centroid (no averaging
    # between two distant aisles merely because their likelihoods are equal).
    kernel = np.exp(-.5*(abs(projected[:,:,None]-projected[:,None,:])/
                         (3.+.10*dist[:,None,:]))**2)
    density = np.sum(kernel*weights[:,None,:],axis=2)
    best = np.argmax(np.where(weights>0,density,-1.),axis=1)
    local = weights*kernel[np.arange(len(projected)),best]
    support = local.sum(1)
    value = (projected*local).sum(1)/np.maximum(1e-9,support)
    return value,support/np.maximum(1e-9,weights.sum(1))


def positions(d):
    z = np.asarray(d['z'],complex)
    n = len(z)
    v = d['active']
    if not n or len(v)!=n or not np.isfinite(v).all():
        raise ValueError('Missing movement history')
    level = d['prior'][:,2]
    usable = np.isfinite(d['prior']).all(1)&np.isfinite(z)&~d['take']
    i = np.arange(n)
    reset = ~usable|np.r_[True,~usable[:-1]|(level[1:]!=level[:-1])]
    start = np.maximum.accumulate(np.where(reset,i,0))
    radio = d['radio']&usable
    seen = (d['mag']|radio)&usable
    q = reliability(d['pts'],d['p'],level,z)
    v = np.where(usable,v,0j)
    cum = np.cumsum(v)
    walk = np.cumsum(abs(v))
    safe = np.where(usable,z,0j)
    bias = direction(safe,cum,q*seen,start)
    lag = np.arange(0,41,2)
    a = i[:,None]-lag
    j = a.clip(0)
    inside = (a>=start[:,None])&seen[j]
    dist = walk[:,None]-walk[j]
    move = cum[:,None]-cum[j]
    initial = safe[j]+move
    rotated = safe[j]+move*np.exp(1j*bias[:,None])
    # Extend the influence of a previous scan only while inertial travel is short.
    age = .5*lag
    plain = inside*np.exp(-age/6.)
    boosted = np.where(radio[j],3.*np.exp(-age/14.),np.exp(-age/6.))
    weights = inside*boosted*(.08+q[j])/(1.+(dist/16.)**2)
    count = inside.sum(1)
    allowed = usable&~radio&(count>=3)
    out = {'prior':z.copy()}
    for key,projection,w in [('history',initial,plain),('radio',initial,weights),
                             ('heading',rotated,weights)]:
        target,support = center(projection,w,dist)
        gain = ((support-.30)/.50).clip(0.,1.)*((count-2)/5.).clip(0.,1.)
        gain *= .9-.45*np.sqrt(q)
        error = target-safe
        edit = gain*error*np.minimum(1.,12./np.maximum(abs(error),1.e-8))
        out[key] = np.where(allowed,z+edit,z)
        if key=='heading':
            gate = allowed & (support>=.6) & (abs(error)>2.)
            out['conservative'] = np.where(gate,z+edit,z)
    return out,dict(quality=q,bias=bias,start=start,can_update=allowed)
