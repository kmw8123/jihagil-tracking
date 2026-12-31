"""Synthetic map smoke test. No station geometry, raw traces or phone identifiers."""

import argparse
import hashlib
import json

import numpy as np
from map_core import FOLDS, load_weights, observe, guide


# Same step-counter simulator as stage10_path/personal/simulate.py.
def footsteps(r,rep):
    """Noisy detected steps per 0.5 s, starting with zero. NaN = unavailable.

    The first few draws describe one synthetic wearer per replay. The tracker
    has no access to those draws, the random seed, or a walk identifier.
    """
    xy=np.asarray(r['xy'],float)
    if xy.ndim!=2 or xy.shape[1]!=2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError('finite n by 2 reference positions required in simulator')
    n=len(xy)
    dx=np.linalg.norm(np.diff(xy,axis=0,prepend=xy[:1]),axis=1)
    if 'height' in r:
        h=np.asarray(r['height'],float)
    elif 'pressure' in r:
        p=np.asarray(r['pressure'],float)
        h=8434.5*np.log(p[0]/p)
    else:h=np.zeros(n)
    if h.shape!=(n,) or not np.isfinite(h).all():raise ValueError('height')
    rise=np.abs(np.diff(h,prepend=h[0]))
    grade=np.minimum(1.,rise/np.maximum(.02,dx))
    payload=('stage10-counter-v1|'+str(r['id'])+'|'+str(rep)).encode()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(payload).digest()[:12],'little'))
    # Assumed variability, not empirically fitted physical constants.
    normal_rate=rng.uniform(1.65,2.12)
    normal_speed=rng.uniform(1.16,1.47)
    power=rng.uniform(.45,.78)
    missed=rng.uniform(.01,.095)
    phase=rng.random()
    fail=rng.uniform(.0007,.004)
    delay=rng.uniform(.04,.37)
    fields=rng.random((n,10))
    # Smooth wearer-to-wearer changes in cadence at a fixed speed.
    from scipy.signal import lfilter
    variation=lfilter([.04],[1.,-.94],fields[:,0]*2.-1.)
    # Steeper horizontal runs have shorter steps. No steps from pure lift motion.
    speed=2.*dx
    rate=normal_rate*(speed/normal_speed)**power*(1.+variation)*(1.+.75*grade)
    rate=np.where(speed<.08,0.,np.clip(rate,.42,3.85))
    cycles=np.floor(phase+np.cumsum(.5*rate))
    contacts=np.diff(cycles,prepend=np.floor(phase))
    measured=((contacts>0)&(fields[:,1]>=missed)).astype(float)
    measured+=((contacts>1)&(fields[:,2]>=missed))
    measured+=fields[:,3]<.009
    # Detector latency and missed reports are independent of simulator GPS errors.
    held=(fields[:,4]<delay)&(measured>0)
    measured=measured-held+np.r_[False,held[:-1]]
    i=np.arange(n)
    lost=np.maximum.accumulate(np.where(fields[:,5]<fail,i+2+(fields[:,6]*10).astype(int),-1))
    measured[lost>=i]=np.nan
    measured[0]=0.
    return measured


def layout(building):
    # Synthetic T-junction. Nothing here denotes a real station.
    k = ("toy_a", "toy_b", "toy_c").index(building)
    junction = 24 + 6*k
    grid = np.arange(-24, 25, .5)
    nodes = np.r_[np.arange(0, 60.5, .5) + 0j, junction + 1j*grid[grid != 0]]
    return junction, nodes


def simulate(building, run):
    """Generate only synthetic observations plus a separate reference in metres."""
    junction, nodes = layout(building)
    seed = 1000 * (1 + ("toy_a", "toy_b", "toy_c").index(building)) + run
    rng = np.random.default_rng(seed)
    turn = (0, -1, 1)[run % 3]
    distance = junction + 21 if turn else 56
    speed = rng.uniform(.8, 1.6)
    n = int(np.ceil(2 * distance / speed)) + 12
    ds = .5 * speed * rng.uniform(.9, 1.1, n)
    ds[0] = 0
    ds[16:21] = 0
    arc = np.minimum(np.cumsum(ds), distance)
    truth = (np.minimum(arc, junction) + 1j*turn*np.maximum(0, arc-junction)
             if turn else arc.astype(complex))
    row = dict(id=building, xy=np.c_[truth.real, truth.imag])
    steps = footsteps(row, run)
    scale = rng.uniform(.8, 1.1)
    phase = .02 * np.cumsum(rng.normal(size=n))
    raw = np.cumsum(np.diff(truth, prepend=truth[0]) * scale * np.exp(1j*phase))
    index = np.arange(6, n, 6)
    acc = rng.uniform(1., 9., len(index))
    z = truth[index] + .5 * acc * (rng.normal(size=len(index)) + 1j*rng.normal(size=len(index)))
    z[2::5] += 13 + 5j
    return dict(raw=raw, steps=steps, index=index, z=z, acc=acc, truth=truth)


def track(nodes, raw, steps, fixes, weights):
    """Exercise both learned components. The T-junction tracker is a demo stub."""
    gait, accepted, scores = observe(raw, steps, fixes, weights)
    # Public toy baseline only. The private full replay uses the 3D graph here.
    base = np.empty_like(raw)
    offset = 0j
    values = dict(zip(accepted["index"], accepted["z"]))
    for i, pos in enumerate(raw):
        if i in values:
            offset = .7*offset + .3*(values[i] - pos)
        base[i] = pos + offset
    target = guide(raw, base, gait["speed"], weights[2])
    # Half-metre grid, at most two orthogonal edges per tick. No route input.
    shown = []
    pos = raw[0]
    for point in target:
        d = nodes - pos
        reachable = nodes[(np.abs(d.real) + np.abs(d.imag)) <= 1.]
        pos = reachable[np.argmin(np.abs(reachable - point))]
        shown.append(pos)
    return dict(xy=np.asarray(shown), speed=gait["speed"],
                gains=scores, admitted=accepted["index"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=sorted(FOLDS), default="ddp",
                        help="Use the weights for a held-out fold only")
    parser.add_argument("--run", type=int, choices=range(3), default=2)
    args = parser.parse_args()
    row = simulate("toy_c", args.run)
    _, nodes = layout("toy_c")
    fixes = {key: row[key] for key in ("index", "z", "acc")}
    out = track(nodes, row["raw"], row["steps"], fixes, load_weights(args.site))
    print(json.dumps(dict(example="toy_c", weight_fold=args.site,
                          ticks=len(out["xy"]), received=len(out["gains"]),
                          accepted=len(out["admitted"]),
                          last_xy_m=[float(out["xy"][-1].real), float(out["xy"][-1].imag)])))


if __name__ == "__main__":
    main()
