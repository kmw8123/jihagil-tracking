"""Learn net step vectors on survey displacements, with no interpolated labels."""
import numpy as np
from tracking.train import xy


def unit(z):
    return z/np.maximum(abs(z),1.e-10)


def window(v, width):
    total = np.cumsum(v,axis=0)
    return total-np.concatenate([np.zeros_like(total[:width]),total[:-width]])


def inputs(raw, delta):
    """Magnitude, relative turns and AHRS/magnetic bearing are the only inputs."""
    v = np.asarray(raw['v'],complex)
    quality = np.asarray(raw['quality'],float)
    turn = np.asarray(raw['turn'],float)
    delta = np.asarray(delta,float)
    if (set(raw)!={'quality','turn','v'} or not len(v) or v.ndim!=1 or
        any(a.shape!=v.shape or not np.isfinite(a).all() for a in (quality,v,turn,delta))
        or (quality<0).any() or (quality>1).any()):
        raise ValueError('Expected aligned inertial signals')
    stride = abs(v)
    u = unit(v)
    weight = (.1+.9*quality)*np.minimum(1.,stride/.20)
    relative = np.exp(1j*(np.cumsum(delta)-.5*delta))
    # Disturbances in the ambient magnetic field are local. A longer window
    # is useful after a disturbance but also more sensitive to gyro drift.
    refs = [u]
    mass = []
    for n in (40,120,300):
        angle = window(weight*u*relative.conj(),n)
        q = np.clip(abs(angle)/window(weight,n).clip(.01),0.,1.)
        mass.append(q)
        refs.append(unit(angle)*relative)
    # An unknown slow residual drift is estimated by coherent phase sums
    # in a bank of frequency hypotheses. Each sum ends at the current tick.
    b = np.deg2rad(np.arange(-2.,2.01,.1))
    time = np.arange(len(v))*.5
    basis = np.exp(1j*(np.cumsum(turn)-.5*turn)[:,None]-1j*time[:,None]*b[None,:])
    corr = window((weight*u)[:,None]*basis.conj(),480)
    amplitude = abs(corr)
    strength = amplitude/window(weight,480)[:,None].clip(1.)
    # Soft weighting avoids heading jumps between adjacent peaks.
    score = (32.*strength-.5*(b/.022)**2)
    mix = np.exp(score-score.max(1,keepdims=True))
    carrier = np.sum(basis*unit(corr)*mix,axis=1)/mix.sum(1)
    refs.append(unit(carrier))
    q = np.mean(np.array(mass),axis=0)
    base = refs[2]
    features = np.column_stack(refs+[base*(quality-.65),base*(stride-.55),
                        base*np.minimum(1.,abs(delta)), (refs[3]-u)*(1.-quality)])
    return stride[:,None]*features, np.clip(.5*q+.25*quality+.25*abs(carrier),0.,1.)


def targets(t, features, marks):
    """Each training label constrains the sum of the predicted displacements."""
    points = xy(marks,marks[0,1:3])
    y = np.diff(points[:,0]+1j*points[:,1])
    k = t.searchsorted(marks[:,0],side='right')
    x = np.diff(np.vstack([np.zeros(features.shape[1]),np.cumsum(features,axis=0)])[k],axis=0)
    use = ((np.diff(marks[:,3])==0)&(abs(y)>=5.)&(np.diff(marks[:,0])<=45.)&
           (np.diff(marks[:,0])>0.)&(abs(x).max(1)>1.))
    scale = np.maximum(9.,abs(y[use]))
    return x[use]/scale[:,None],y[use]/scale


def fit(rows):
    """Complex-valued robust ridge regression, regularized toward a shared scale."""
    x,y = [np.concatenate(col) for col in zip(*rows,strict=True)]
    if len(x)<24 or x.shape[1]!=9 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Insufficient clean survey displacements')
    prior = np.array([.12,.16,.32,.20,.20,0.,0.,0.,0.],complex)
    ridge = np.diag([2.,2.,2.,2.,2.,4.,5.,4.,4.])
    coef = prior
    for _ in range(8):
        w = 1./np.sqrt(1.+(abs(y-x @ coef)/.23)**2)
        xt = x.conj().T*w
        coef = np.linalg.solve(xt @ x+ridge,xt @ y+ridge @ prior)
    return coef


def predict(raw, delta, coef):
    features,quality = inputs(raw,delta)
    if np.shape(coef)!=(features.shape[1],) or not np.isfinite(coef).all():
        raise ValueError('Bad coefficients')
    v = features @ coef
    speed = abs(raw['v'])
    v = unit(v)*np.clip(abs(v),.72*speed,1.22*speed)
    return dict(v=v,turn=np.asarray(delta),quality=quality)
