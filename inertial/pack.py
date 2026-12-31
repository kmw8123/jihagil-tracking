"""Prepare the historical IPIN training set, using train inputs only."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.signal import lfilter
from . import motion, attitude
from .data import WIDTH, encode, HERE, check, sha

TRAIN = {"2018":22,"2022":89,"2025":72}

def files(root):
    seen = set()
    for site, n in TRAIN.items():
        paths = sorted((root/site).glob("train-*.npz"))
        check(len(paths)==n, f"Expected {n} training walks for {site}, got {len(paths)}")
        for f in paths:
            with np.load(f, allow_pickle=False) as z:
                raw = {k: z[k] for k in ("ACCE","GYRO","PRES","GNSS")}
                y, q = z["POSI"], z["AHRS"]
            import hashlib
            key = hashlib.sha256(raw["ACCE"].tobytes()).digest()
            check(key not in seen, "Repeated accelerometer trace")
            seen.add(key)
            yield site, raw, y, q

def xy(ref,origin):
    return (ref[:,[2,1]]-origin[::-1])*[111320*np.cos(np.deg2rad(origin[0])),111320]

def smooth(x,a):
    return lfilter([a],[1.,a-1],x,axis=0)
def direction(a,t,turn,acc,mag):
    grid=t[:,None]+np.arange(-24,1)*.02
    if len(a):
        q,good=motion.at(a,grid,.16)
        x,y,z=q.transpose(2,0,1)
        w=np.sqrt(np.maximum(0.,1-x*x-y*y-z*z))
        top=(2*(x*y-w*z)+1j*(1-2*(x*x+z*z)))*good
    else:
        av,ok=motion.at(acc,grid,.16)
        mv,mok=motion.at(mag,grid,.24)
        unit=lambda v:v/np.maximum(.0001,np.linalg.norm(v,axis=-1,keepdims=True))
        u=unit(smooth(av.mean(1),.7))
        east=unit(np.cross(mv.mean(1),u))
        north=np.cross(u,east)
        top=(east[:,1]+1j*north[:,1])[:,None]*(ok&mok)
    phi=turn.cumsum()
    phase=np.mean(top*np.exp(-1j*(phi[:,None]+turn[:,None]*np.arange(-24,1)/25)),axis=1)
    return phase,phi

def features(raw,a,mag,start):
    # Encoder is purely mathematical. Missing gyro leaves the acceleration features active.
    acc=raw['ACCE']
    has=len(raw['GYRO'])>0
    if not has:raw=dict(raw,GYRO=np.c_[acc[:,0],np.zeros_like(acc[:,1:])])
    o=motion.encode(raw,start[0])
    t=o['t']
    turn=attitude.propagate(raw,start[0],t) if has else np.zeros(len(t))
    phase,phi=direction(a,t,turn,acc,mag)
    # Only accelerometer-based statistics for the gait branch, also for gyro dropouts.
    cols=[j+b for b in (0,43) for j in [0,1,2,7,8,9,14,15,16,21,22,23,*range(28,43)]]
    x=o['X'][:,cols]
    energy=x[:,3]
    return dict(t=t,x=x.astype('f'),energy=energy,turn=turn,phase=phase,phi=phi,
                valid=o['valid'],p=o['p'],start=start,hasgyro=np.array(has))

def train_pack(root):
    xs,targets,windows = [],[],[]
    counts,walks,all_ticks = {},{},{}
    for site,raw,y,ahrs in files(root):
        w = features(raw, ahrs, np.empty((0,4)), y[0])
        t = w["t"]
        a = encode(w,raw)
        xyref = xy(y,y[0,1:3])
        filt = smooth(w["phase"], .25 if w["hasgyro"] else .62)
        eta = w["phi"] - .5*w["turn"] + np.angle(filt)
        ok = w["valid"] & (np.abs(filt)>.01)
        start = len(targets)
        for i,(left,right) in enumerate(zip(y,y[1:])):
            lo,hi = t.searchsorted([left[0],right[0]],side='right')
            dt = right[0]-left[0]
            d = xyref[i+1]-xyref[i]
            if (left[3]!=right[3] or dt<3 or dt>125 or np.linalg.norm(d)>3*dt or hi-lo<1.84*dt
                    or not w['hasgyro'] or w['valid'][lo:hi].mean()<.92):
                continue
            skip = max(0,lo-16)
            k = slice(skip,hi)
            mask = np.arange(skip,hi)>=lo
            local = w['phi'][k]-.5*w['turn'][k]
            windows.append(np.c_[a[k],np.cos(local),np.sin(local),
                                 np.cos(eta[k]),np.sin(eta[k]),mask&w['valid'][k],mask&ok[k]].astype('f'))
            targets.append((d[0],d[1],dt,int(site)))
        all_ticks[site] = all_ticks.get(site,0)+len(t)
        counts[site] = counts.get(site,0)+len(targets)-start
        walks[site] = walks.get(site,0)+int(len(targets)>start)
        xs.append(a)
    check(counts=={"2018":287,"2022":971,"2025":532},"Different training intervals")
    data = np.concatenate(xs)
    mean = data.mean(0,dtype='d')
    std = data.std(0,dtype='d')
    waves = data[:,:WIDTH].reshape(-1,6)
    mean[:WIDTH] = np.tile(waves.mean(0,dtype='d'),25)
    std[:WIDTH] = np.tile(waves.std(0,dtype='d'),25)
    mean[[-7,-4,-1]],std[[-7,-4,-1]] = 0.,1.
    offsets = np.r_[0,np.cumsum([len(x) for x in windows])]
    info = dict(training_records=TRAIN,ticks=all_ticks,supervised_walks=walks,intervals=counts)
    return dict(rows=np.concatenate(windows),offsets=offsets,targets=np.array(targets,'f'),
                mean=mean.astype('f'),std=np.maximum(.005,std).astype('f'),
                info=json.dumps(info),source=sha(HERE/'data.py'))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Output of inertial.import_ipin")
    cli.add_argument("out", type=Path, help="New training pack, e.g. runs/ipin/train.npz")
    args = cli.parse_args()
    pack = train_pack(args.root)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as out:
        np.savez(out,**pack)
    print(pack["info"], pack["rows"].shape)
