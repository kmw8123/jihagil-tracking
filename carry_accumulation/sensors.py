"""Past-only inertial and magnetic candidate movements. No coordinates or truth labels."""
from hashlib import sha256
from itertools import islice
import numpy as np

from carry_cap.records import require,walks
from carry_heading import model
from tracking.motion import at


def paired():
    """Existing development readers only. Join magnetic readings by identical accelerometry."""
    from magnetic_carry.study import runs
    match = {}
    def key(x):
        return sha256(np.asarray(x,dtype='<f8').tobytes()).digest()
    stream = runs()
    try:
        # First 41 only. Do not open the Tyrex training streams here.
        for ds,mode,parts in islice(stream,41):
            require(ds in ('OxIOD','WU') and len(parts)>=3,'Not an approved magnetic record')
            t,a,b = parts[:3]
            stamp = key(np.c_[t,a])
            require(stamp not in match,'Duplicate field pairing')
            match[stamp] = ds,mode,np.c_[t,b]
    finally:
        stream.close()
    require(len(match)==41,'Missing magnetic walk')
    for w in walks():
        field = None
        if w.dataset!='Tyrex':
            stamp = key(w.acc)
            require(stamp in match,'Magnetic/IMU mismatch')
            ds,mode,field = match.pop(stamp)
            require((ds,mode)==(w.dataset,w.mode),'Different magnetic group')
        yield w,field
    require(not match,'Unpaired magnetic record')


def zero_rate(acc,gyro):
    """Update the phone-frame gyro offset *after* a complete quiet second."""
    n = int(min(acc[-1,0],gyro[-1,0]))
    grid = np.arange(1,n*100+1).reshape(-1,100)/100.
    a,valid_a = at(acc,grid,.08)
    g,valid_g = at(gyro,grid,.08)
    require(valid_a.all() and valid_g.all() and n>=1,'IMU coverage')
    average = g.mean(1)
    quiet = ((np.linalg.norm(a,axis=2).std(1)<=.2)
             & (np.linalg.norm(g,axis=2).mean(1)<=.08)
             & (np.sqrt(np.mean(np.sum((g-average[:,None])**2,axis=2),axis=1))<=.03))
    state = np.zeros((n+1,3))
    for i,rate in enumerate(average):
        state[i+1] = state[i]
        if quiet[i]:
            observed = rate*min(1.,.04/max(np.linalg.norm(rate),1.e-10))
            state[i+1] += .25*(observed-state[i])
    index = np.searchsorted(np.arange(1,n+1),gyro[:,0],side='left')
    corrected = np.column_stack([gyro[:,0],gyro[:,1:]-state[index]])
    return corrected,int(quiet.sum())


def magnetic_rotation(field,axes,start,hz):
    """Only the change in direction of a projected local field is observable."""
    n,width,_ = axes.shape
    require(hz in (1,2) and width*hz==100 and 1<=start<=n and
            field.ndim==2 and field.shape[1]==4 and np.isfinite(field).all(),'Magnetic input')
    values,valid = at(field,np.arange(1,n*width+1)/100.,.25)
    require(valid.all(),'Magnetic coverage')
    projection = (axes*values.reshape(n,width,3)).sum(2).mean(1)
    signal = projection.conj()/np.maximum(abs(projection),15.)
    # Same 24 s averaging and confidence criterion as axis_carry.drift.correct.
    sums = np.r_[0j,signal.cumsum()]
    right = np.arange(1,n+1)
    left = (right-24*hz).clip(0)
    mean = (sums[right]-sums[left])/(right-left)
    ref = mean[start-1]
    reliable = (abs(mean)>=.2) & (abs(ref)>=.2)
    angle = np.angle(mean*ref.conjugate())
    gain = reliable*np.clip((np.degrees(abs(angle))-10.)/30.,0.,1.)
    return np.exp(1j*gain[start:]*angle[start:])


def moves(acc,gyro,field,start,models,prior=None):
    """Return vectors in the frame of the supplied launch direction."""
    obs = model.sensors(acc,gyro,start)
    corrected_gyro,quiet = zero_rate(acc,gyro)
    shifted = model.sensors(acc,corrected_gyro,start) if quiet else obs
    if field is not None:
        full,half,_ = model.project(acc,gyro)
    result = {}
    for key,s in obs.items():
        first = s['start']
        pred = model.infer(s,models[key])
        fixed_axis = model.infer(shifted[key],models[key])['axis']
        vectors = dict(raw=pred['raw'],corrected=pred['corrected'],
                       zero=abs(pred['corrected'])*fixed_axis)
        if field is not None:
            angle = magnetic_rotation(field,full if key=='whole' else half,first,s['hz'])
            vectors['magnetic'] = pred['corrected']*angle
        else:
            vectors['magnetic'] = vectors['corrected'].copy()
        if prior is not None and key=='whole':
            speed = prior.predict(s['speed'])[first:]
            vectors.update(prior=speed*s['axis'][first:],prior_adjusted=speed*pred['axis'])
        for v in ('corrected','zero','magnetic'):
            np.testing.assert_allclose(abs(vectors[v]),abs(vectors['raw']),atol=1.e-9,rtol=0.)
        result[key] = vectors
    return result,quiet


def checked(w,field,start,models,prior):
    active = prior if w.dataset=='Tyrex' else None
    full,quiet = moves(w.acc,w.gyro,field,start,models,active)
    end = min(w.acc[-1,0],w.gyro[-1,0])
    cut = max(start+1.25,.5*(start+end))
    clip = lambda x:x[x[:,0]<=cut] if x is not None else None
    early,_ = moves(clip(w.acc),clip(w.gyro),clip(field),start,models,active)
    for name,methods in early.items():
        for method,short in methods.items():
            long = full[name][method]
            require(0<len(short)<len(long),'Invalid cutoff')
            np.testing.assert_allclose(short,long[:len(short)],atol=1.e-8,rtol=0.)
    return full,quiet
