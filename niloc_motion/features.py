"""Extract one displacement feature row per elapsed second, using past samples only."""
import numpy as np
from scipy.spatial.transform import Rotation
from tracking import motion
from . import HERE, LOCAL, WEIGHTS, digest, prepare, write

HZ = 200


def unit(z):
    return z/np.maximum(abs(z),1e-8)


def history(x, width):
    end = np.arange(1,len(x)+1)
    begin = (end-width).clip(0)
    total = np.cumsum(np.r_[np.zeros_like(x[:1]),x],axis=0)
    return (total[end]-total[begin])/(end-begin)[:,None]


def encode(a):
    if set(a)!={"ACCE","GYRO","AHRS","PRES"} or len(a["PRES"]):
        raise ValueError("Use synchronized sensor channels only")
    n = (len(a["ACCE"])-1)//HZ
    if n<1:
        raise ValueError("No complete second")
    raw = {"PRES":a["PRES"]}
    def synced(key):
        v = a[key][:n*HZ+1].copy()
        clock = np.arange(len(v))/HZ
        if len(v)!=n*HZ+1 or not np.isfinite(v).all() or np.max(abs(v[:,0]-clock))>=1e-4:
            raise ValueError("Non-synchronous IMU")
        # Restore the declared tick times, avoiding roundoff in 2 Hz windows.
        v[:,0] = clock
        raw[key] = v
        return v[1::4,1:]
    acc, gyro, xyz = (synced(key) for key in ("ACCE","GYRO","AHRS"))
    obs = motion.encode(raw,0.)
    if not obs["valid"].all() or len(obs["t"])!=2*n:
        raise ValueError("IMU gap")
    with np.load(WEIGHTS,allow_pickle=False) as f:
        speed = motion.predict(obs,dict(f)).reshape(n,2).mean(1)
    w = np.sqrt((1.-(xyz*xyz).sum(1)).clip(0.))
    r = Rotation.from_quat(np.column_stack((xyz,w)))
    gravity = r.inv().apply([0,0,1])
    axes = r.as_matrix().reshape(n,50,3,3).mean(1)
    world = axes[:,0,:]+1j*axes[:,1,:]
    # Follow the screen normal on an upright phone. Project screen top when flat.
    ref = unit(np.where(abs(world[:,2])>.4,world[:,2],world[:,1]))
    ref[abs(ref)<.9] = 1.+0j
    frame = world*ref.conj()[:,None]

    def align(v):
        x,y,z = r.apply(v).reshape(n,50,3).transpose(2,0,1)
        h = (x+1j*y)*ref[:,None].conj()
        return np.stack([h.real,h.imag,z],axis=2)

    a3,g3 = align(acc),align(gyro)
    a3[:,:,2] -= 9.80665
    u = np.dstack([a3,g3])
    centred = u-u.mean(1,keepdims=True)
    norm = u.std(1)+.04
    normalized = centred/norm[:,None,:]
    moment = (centred*np.linspace(1,-1,50)[None,:,None]).mean(1)
    features = [speed[:,None],frame.real,frame.imag,axes[:,2,:],
                gravity.reshape(n,50,3).std(1),u.mean(1),norm,moment,
                obs["turn"].reshape(n,2),np.column_stack((abs(world[:,1]),abs(world[:,2])))]
    for lag in (0,5,12):
        # Include gait phase relations between horizontal acceleration, vertical
        # acceleration and rotation in the same gravity-aligned frame.
        cov = normalized[:,lag:].transpose(0,2,1) @ normalized[:,:50-lag]/(50-lag)
        features.append(cov.reshape(n,-1))
    current = np.column_stack(features)
    old = obs['X'].reshape(n,2,-1).mean(1)
    x = np.column_stack((current,history(current,4),old,history(old,4)))
    if not np.isfinite(x).all():
        raise ArithmeticError("Invalid motion feature")
    return dict(x=x.astype('f'),ref=ref,v=speed,t=obs["t"][1::2])


def source():
    return {key:digest(HERE/key) for key in ("features.py","split.json","../tracking/motion.py",
              "../niloc_source/walk.py","../niloc_source/acquire.py")}


def cache(part):
    from niloc_source.walk import channels
    groups = prepare()
    if part=="internal":
        from .run import check
        check()
    meta = dict(source=source(),files={})
    for site,k,_ in groups[part]:
        a = channels(site,k)
        r = encode(a)
        if k==1:
            n = len(r["t"])//2
            prefix = encode({key:v[:n*HZ+1] for key,v in a.items()})
            for key,v in prefix.items():
                np.testing.assert_allclose(v,r[key][:n],atol=1e-6,rtol=0.)
        p = LOCAL/f"{site}-{k}.npz"
        if not p.exists():
            np.savez(p,**r)
        else:
            with np.load(p,allow_pickle=False) as stored:
                for key,v in r.items():
                    np.testing.assert_array_equal(stored[key],v)
        meta["files"][p.name] = digest(p)
    if source()!=meta["source"]:
        raise ValueError("Changed while extracting")
    write(LOCAL/f"{part}.json",meta)
    print(part,len(meta["files"]),flush=True)


if __name__=="__main__":
    cache("fit")
    cache("selection")
