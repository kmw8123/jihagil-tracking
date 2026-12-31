"""Transform phone streams to 2 Hz odometry without intermediate location labels."""
from functools import lru_cache

import numpy as np
from scipy.special import expit

from inertial import data, infer, pack
from inertial.pack import smooth
from . import activity, model, upstream

CHANNELS = "local phase spin yaw mlp cnn ok context baro gyro".split()


@lru_cache(None)
def frozen():
    return infer.weights(data.HERE / "epoch-15.npz")


def encode(raw, origin, params=None):
    """origin is the known start row. No future POSI rows are accepted."""
    if set(raw) - {"ACCE", "GYRO", "AHRS", "MAGN", "GNSS", "PRES"} or np.shape(origin) != (4,):
        raise ValueError("Expected sensor streams and one start row only")
    w = pack.features(raw, raw["AHRS"], raw.get("MAGN", np.empty((0,4))), origin)
    n = len(w["t"]) + 1
    net = upstream.load("speed")
    x = np.clip((w["x"] - net["mu"]) / net["sd"], -5, 5)
    speed = 3 * expit(np.tanh(x @ net["W"] + net["b"]) @ net["v"] + net["c"])
    filt = smooth(w["phase"], net["alpha"].item() if w["hasgyro"] else .62)
    valid = w["valid"] & (np.abs(filt) > .01)
    inputs = data.encode(w, raw)
    motion = infer.Stream(frozen() if params is None else params).step(inputs)
    h = activity.observe(w["t"], raw["ACCE"], raw["GYRO"])
    channels = dict(phase=w["phase"], local=w["phi"]-.5*w["turn"], spin=w["turn"],
                    mlp=speed, ok=valid, cnn=motion[:,0], yaw=motion[:,1],
                    baro=inputs[:,-5], context=h)
    out = {k: np.r_[np.zeros_like(v[:1]), v] for k, v in channels.items()}
    out["gyro"] = np.full(n, bool(w["hasgyro"]))
    out["t"] = np.r_[0., w["t"] - origin[0]]
    out["peaks"] = model.peaks(raw["ACCE"], origin[0], n)
    return out


def ema(x,b):
    return smooth(x,b)/np.maximum(1e-9,smooth(np.ones(len(x)),b)).reshape((-1,)+(1,)*(x.ndim-1))

def design(q):
    v=q['cnn'].astype(float)
    s=q['mlp']-v
    t=q['spin']
    g=np.full(len(v),float(q['gyro']))
    p=q['phase']
    u=np.exp(1j*(q['local']-q['a']))
    def innovation(b):
        z=ema(p,b)
        return np.clip(np.angle(z*u),-1.,1.)*np.minimum(1.,np.abs(z)*3.)
    slow,middle,fast=map(innovation,(.013,.065,.75))
    swing=np.minimum(1.,ema(abs(t),.2))
    D=np.c_[slow*g,middle*g,fast*g,q['yaw'],np.clip(t,-.7,.7),ema(t,.12),
            middle*swing*g,slow*swing*g,fast*(1-g),middle*(1-g)]
    h=np.abs(q['baro']).clip(0,2)
    b=ema(h,.1)
    walk,up,down,still=q['context'].T
    stairs=up+down
    lively=ema(stairs,.25)
    pulse=np.abs(stairs-lively)
    C0=np.c_[v,s,v*b,v*h,v*swing,v*(v-1.),s*b,s*swing,s*(v-1.)]
    C=np.c_[C0,v*stairs,v*still,v*lively,s*stairs,s*still,
            s*lively,v*stairs*b,s*stairs*b,v*pulse,v*(up-down)*np.sign(q['baro'])]
    return D, C


def features(q):
    D,C=design(q)
    g=float(q['gyro'])
    up=np.clip(ema(np.abs(q['baro']),.08),0.,1.)
    conf=np.minimum(abs(ema(q['phase'],.25)),1.)
    slow_v=ema(q['cnn'],.08)
    D=np.c_[D,D[:,:3]*up[:,None],D[:,:3]*(1.-conf[:,None]),q['yaw']*up]
    v=q['cnn']
    C=np.c_[C,v*(slow_v-1.),v*(1-conf)*g,v*np.clip(np.abs(q['spin']),0,1),v*up*(slow_v-1.)]
    return D,C


def trajectory(a):
    """Apply the frozen training-only joint residual and cautious speed blend."""
    q = {k: a[k][1:] for k in CHANNELS}
    q["gyro"] = bool(a["gyro"][0])
    net = upstream.load("speed")
    filt = smooth(q["phase"], net["alpha"].item() if q["gyro"] else .62)
    q["a"] = q["local"] + np.angle(filt)
    D, C = features(q)
    b = net["residual"]
    yaw = .48*np.tanh((D @ b[:17])/.48)
    dv = .65*np.tanh((C @ b[17:])/.65)
    unstable = np.clip(np.abs(D[:,0])/.38, 0, 1.)
    strength = ema(unstable, .08) if q["gyro"] else np.full(len(yaw), .5)
    angle = q["a"] + yaw*strength
    speed = np.clip(q["cnn"] + .5*dv*strength, 0., 3.)
    inc = .5*speed*q["ok"]*np.exp(1j*angle)
    pos = np.cumsum(inc)
    idx = np.maximum.accumulate(np.where(q["ok"], np.arange(len(pos))+1, 0))
    delta = np.diff(np.r_[0j, pos][idx], prepend=0j)
    return np.r_[0j, np.cumsum(abs(delta)*np.exp(1j*q["a"]))]


def features_for_rank(ticks, receipts):
    raw = ticks["raw"] if "raw" in ticks else trajectory(ticks)
    obs = {"index": receipts["rx"], "z": receipts["rxz"], "acc": receipts["rxa"]}
    paths, kept, p, delay = upstream.stage8(ticks["t"], raw, obs)
    return dict(**{k: ticks[k] for k in CHANNELS}, t=ticks["t"], raw=raw, p=p,
                delay=delay, **paths, **kept), ticks["peaks"]
