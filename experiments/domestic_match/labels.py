"""Domestic scoring only. Never import AR labels from the online tracker."""
import numpy as np
from scipy.spatial.transform import Rotation
from recorder.trajectory import io
from recorder.trajectory.align import segment_poses, local_motion, interpolate

S = 10**9

def arrays(path):
    s, = io.sources(path)
    m = io.metadata(s)
    d, _, digest, approx, _ = io.read(s, m)
    if approx:
        raise ValueError("Unverified clock")
    t = np.arange(1 + m["duration_ns"] // (S//2)) * .5
    pose = d.pop("pose")
    time, x, seg, _ = segment_poses(pose, [])
    xyz, _ = local_motion(time, x, seg)
    y, ids = interpolate(time, xyz, seg, (t*S).astype("i8"))
    j = np.searchsorted(pose[:,1], t*S, side="right")-1
    q = pose[j.clip(0),6:10]
    ok = (j>=0) & (seg[j.clip(0)]==ids) & (ids>=0)
    cam = np.full(len(t), np.nan+0j)
    dirs = Rotation.from_quat(q[ok]).apply([0.,0.,-1.])
    z = dirs[:,0] - 1j*dirs[:,2]
    cam[ok] = z/np.maximum(abs(z),1e-9)/1j
    d.pop("mag", None)
    return dict(t=t, **d,
                ref=y[:,0]+1j*y[:,1], h=y[:,2], ids=ids, cam=cam, digest=digest,
                complete=m["status"]=="complete", ios=m["platform"]=="ios")

def evaluate(a, path, start=2.):
    """Independent scoring in a frame registered only at 2 seconds.
    Sensor estimate is already referenced to forward = +i at startup.
    """
    ids,p = a["ids"],a["ref"]
    k = np.arange(len(ids))
    st = int(start*2)
    valid = (ids[st]>=0) & (ids==ids[st]) & (k>=st)
    last = np.max(k[valid],initial=st)
    ref = np.where(valid,p-p[st],np.nan)
    chord = ref[np.minimum(k+2,last)] - ref[np.maximum(k-2,st)]
    delta = (path-path[st])*a["cam"][st] - ref
    with np.errstate(invalid="ignore", divide="ignore"):
        signed = (delta*(chord/abs(chord)).conj()).real
    r = abs(delta)
    e = np.where(abs(chord)>=.5,abs(signed),r)
    errors=np.c_[e,r,signed]
    errors[:st+1]=np.nan
    return errors[5:]

def metrics(errors):
    e,r,signed = errors.T
    return dict(n=len(e),along3=int(sum(e<=3)),radial3=int(sum(r<=3)),radial5=int(sum(r<=5)),
                missing=int(sum(~np.isfinite(e))),ahead=int(sum(signed>3)),behind=int(sum(signed< -3)),
                mae=float(np.nanmean(e)) if np.isfinite(e).any() else None)
