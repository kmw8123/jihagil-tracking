"""Check the exact clocks queried by existing replay without changing its features."""
from array import array
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import pack

import numpy as np

from field_eval.score import _first
from recorder.bridge import _DEFAULT_AGE_S, _KEYS
from recorder.recording import iter_inputs
from tracking.motion import DT, HZ, N

ROLES = ("train", "validation", "reference", "evaluate")
NS = 10**9


class Rejected(ValueError):
    def __init__(self, report):
        super().__init__("측정 묶음 전체를 보류했습니다.")
        self.report = report


def _clocks(file, magnetic):
    """Keep time pairs only. Hash ordered raw IMU before any delay/quality filters."""
    limits = {k: round(v*NS) for k,v in _DEFAULT_AGE_S.items()}
    if magnetic:
        limits.update(AHRS=NS//2, MAGN=NS//2)
    pairs = {k: array("q") for k in limits}
    hashes = {k: sha256(k.encode("ascii")) for k in ("ACCE", "GYRO")}
    measured = {k: array("q") for k in hashes}
    start = {}
    for row in iter_inputs(file, include_rotation=magnetic, include_magnetic=magnetic):
        key = _KEYS[row.channel]
        if key in hashes:
            relative = row.t_ns - start.setdefault(key,row.t_ns)
            hashes[key].update(pack(">qddd", relative, *(v or 0. for v in row.values)))
            measured[key].append(row.t_ns)
        if row.recv_ns-row.t_ns <= limits[key]:
            pairs[key].extend((row.t_ns,row.recv_ns))
    stamp = tuple(h.digest() for h in hashes.values()) if len(start)==2 else None
    data = {k:np.frombuffer(a,np.int64).reshape(-1,2) for k,a in pairs.items()}
    data.update({"measured_"+k:np.frombuffer(a,np.int64) for k,a in measured.items()})
    return data, stamp


def sample(clock, grid, ttl):
    """Mirror float arrival selection, then require both clocks in integer ns."""
    grid = np.asarray(grid)
    if not len(clock):
        empty = np.zeros(grid.shape,bool)
        return np.full(grid.shape,-1,int), empty, empty
    arrived = clock[:,1]/NS
    idx = np.searchsorted(arrived,grid,side="right")-1
    accepted = (idx>=0) & (grid-arrived[idx]<=ttl)
    q = np.rint(grid*NS).astype(np.int64)
    fresh = accepted & (clock[idx,1]<=q) & (q-clock[idx,0]<=round(ttl*NS))
    return idx, accepted, fresh


def _counts(measured, clock, ticks):
    # Unique measurement times are strictly increasing in the recorder reader.
    # Count (tick-DT, tick], received by tick, without resampling.
    end = np.rint(ticks*NS).astype(np.int64)
    start = end-round(DT*NS)
    actual = np.searchsorted(measured,end,side="right")-np.searchsorted(measured,start,side="right")
    right = np.searchsorted(clock[:,1],end,side="right")
    left = np.searchsorted(clock[:,0],start,side="right")
    return np.stack([actual,np.maximum(0,right-left)])


def assess(clock,t0):
    end = max([t0]+[clock[k][-1,1]/NS for k in _DEFAULT_AGE_S if len(clock[k])])
    ticks = t0+np.arange(1,int(np.floor((end-t0)/DT))+1)*DT
    if not len(ticks):
        return {"empty_walks":1}
    out = Counter(ticks=len(ticks))

    def use(name,key,grid,ttl):
        idx,old,fresh = sample(clock[key],grid,ttl)
        out["expired_"+name] += int((old & ~fresh).sum())
        return idx,old,fresh

    # Same queries as tracking.motion.encode and tracking.attitude.propagate,
    # including pre-start history used in the first feature windows.
    pre = t0-np.arange(3*N-1,-1,-1)/HZ
    steps = ticks[:,None]-np.arange(N-1,-1,-1)[None,:]/HZ
    grid = np.r_[pre,steps.ravel()]
    _,a,fa = use("acc","ACCE",grid,.16)
    _,g,fg = use("gyro","GYRO",grid,.16)
    ready = lambda x: x[3*N:].reshape(-1,N).mean(1)>.7
    measured,received = np.minimum.reduce([
        _counts(clock["measured_"+key],clock[key],ticks) for key in ("ACCE","GYRO")])
    # Protocol design for new collections, not a statement about positioning accuracy.
    rate = measured>.7*N
    timely = received>.7*N
    out["receipt_imu_ticks"] = int(ready(a & g).sum())
    out["fresh_imu_ticks"] = int(ready(fa & fg).sum())
    out["under_rate_ticks"] = int((~rate).sum())
    out["late_imu_ticks"] = int((rate & ~timely).sum())
    out["insufficient_fresh_ticks"] = int((~ready(fa & fg)).sum())
    out["protocol_imu_ticks"] = int((ready(fa & fg) & timely).sum())
    pressure = np.r_[t0,ticks][:,None]-np.arange(12)[None,:]*.2
    use("pressure","PRES",pressure,1.2)
    if "MAGN" in clock:
        use("rotation","AHRS",ticks[:,None]+np.arange(-24,1)*.02,.16)
        grid = ticks[:,None]-np.arange(9,-1,-1)/20.
        _,a,fa = use("field_acc","ACCE",grid,.20)
        j,b,fb = use("magnetic","MAGN",grid,.25)
        # Count possible pairs, not magnetic-vector quality or position fixes.
        enough_pairs = (a & b).sum(1)>=5
        usable = fa & fb
        # Valid indices are monotone. Do not count repeated reads as new vectors.
        seen = np.maximum.accumulate(np.where(usable,j,-1),axis=1)
        unique = ((np.diff(seen,prepend=-1,axis=1)>0) & usable).sum(1)
        out["receipt_pair_ticks"] = int(enough_pairs.sum())
        out["fresh_pair_ticks"] = int((usable.sum(1)>=5).sum())
        out["sparse_field_ticks"] = int(((usable.sum(1)>=5) & (unique<5)).sum())
    return dict(out)


def inspect(groups, *, magnetic=False):
    """Audit all submitted roles jointly. Never return per-file IDs, digests or times."""
    if not groups or not set(groups)<=set(ROLES):
        raise ValueError("Unknown or empty collection")
    sessions,signals = set(),set()
    counts = Counter()
    total = Counter()
    for role,files in groups.items():
        for file in files:
            session,(t0,_) = _first(file)
            if not isinstance(session,str) or not session.strip():
                raise ValueError("Missing session")
            clock,stamp = _clocks(file,magnetic)
            counts[role] += 1
            total["duplicate_sessions"] += int(session in sessions)
            total["duplicate_imu"] += int(stamp is not None and stamp in signals)
            total["missing_imu"] += int(stamp is None)
            sessions.add(session)
            if stamp is not None:
                signals.add(stamp)
            total.update(assess(clock,t0))
    if not counts:
        raise ValueError("No recordings")
    failures = [k for k,n in total.items() if n and k.startswith(
        ("duplicate_", "missing_", "empty_", "expired_", "insufficient_", "sparse_",
         "under_rate_", "late_"))]
    return dict(accepted=not failures, magnetic=magnetic, groups=dict(counts),
                reasons=sorted(failures), counts=dict(total))


def checked(groups, *, magnetic=False):
    """Return the very ZIP snapshots inspected, or reject the whole collection."""
    def freeze(file):
        return BytesIO(file.getvalue() if isinstance(file,BytesIO) else Path(file).read_bytes())
    files = {role:[freeze(file) for file in batch] for role,batch in groups.items()}
    report = inspect(files,magnetic=magnetic)
    if not report["accepted"]:
        raise Rejected(report)
    for batch in files.values():
        for f in batch:
            f.seek(0)
    return files,report
