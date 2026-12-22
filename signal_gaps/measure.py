"""Replay only the fixed step_align model. Marker diagnostics are computed afterwards."""
import numpy as np

from motion_bank.model import LAG
from route_vote.audit import clock, source, state, history, xy
from route_vote.follow import (jobs, record, inertial, apply_guard, load_config, observations,
                               causal, likelihood, models, isolated, tracks)
from signal_match.extract import target
from signal_match.features import wifi, bluetooth
from tracking.motion import at
from walking_signal.local import display


def bounds(t, i, stamps):
    # Events after the preceding prediction and through this prediction, never after it.
    stamps = np.unique(stamps)
    at = stamps.searchsorted(np.r_[t[0]-.5, t[i]], side='right')
    return np.diff(at)


def integrate(v, i):
    return np.diff(np.r_[0, np.cumsum(v)[i]])


def offsets(chord, v):
    # Directions are undefined when either displacement vanishes.
    angle = np.abs(np.angle(v*chord.conj(), deg=True))
    return np.where((abs(chord) >= 5.) & (abs(v) >= 1.), angle, np.nan)


def sequence(err, same, ts):
    """One row per scored marker. Position success is horizontal only unless named joint."""
    n = len(err)
    if not n or not np.isfinite(err).all() or (np.diff(ts) <= 0).any():
        raise ValueError('Missing or unordered observations')
    bad = err > 5.
    hit = same & ~bad
    j = np.arange(n)
    nxt = np.minimum.accumulate(np.where(bad, n, j)[::-1])[::-1]
    start = np.maximum.accumulate(np.where(bad, -1, j))+1
    prev = np.r_[False, bad[:-1]]
    return dict(err=err, same=same, xy_only=bad & same, joint=hit, first=j == 0,
                last=j == n-1, prev_bad=prev, prev_floor_bad=np.r_[False, ~same[:-1]],
                next_bad=np.r_[bad[1:], False], next_joint=np.r_[hit[1:], False],
                next_floor_bad=np.r_[~same[1:], False],
                streak=np.where(bad, nxt-start, 0), new_bad=bad & ~prev,
                wait_marks=np.where(nxt < n, nxt-j, -1),
                wait_seconds=np.where(nxt < n, ts[nxt.clip(max=n-1)]-ts, np.nan),
                next_seconds=np.r_[np.diff(ts), np.nan])


def signals(job, t, i, o, feat):
    with np.load(target(job), allow_pickle=False) as f:
        w, b, m = (f[k] for k in ('WIFI','BLE4','MAGN'))
    with np.load(source(job), allow_pickle=False) as f:
        gps, acc = f['GNSS'], f['ACCE']
    _, wf = wifi(t, w, m)
    ble = bluetooth(t, b)[:, -1] > 0
    mag, ok = feat['field'][1], feat['combined'][1]
    radio = wf | ble
    np.testing.assert_array_equal(radio | mag, ok)
    counts = dict(ticks=integrate(np.ones(len(t), int), i))
    for key, flag in dict(wifi=wf, ble=ble, radio=radio, mag=mag, any=ok,
                          imu=o['valid'], pressure=np.isfinite(o['p'][1:])).items():
        counts[key] = flag[i]
        counts[key+'_ticks'] = integrate(flag.astype(int), i)
    for key, stamps in [('wifi', w[:, 0]), ('ble', b[:, 0]), ('gps', gps[:, 0])]:
        counts[key+'_receipts'] = bounds(t, i, stamps)
    # Mirror the magnetic feature readiness predicate at the scored ticks.
    tm = t[i, None]-np.arange(9,-1,-1)/20.
    ac, va = at(acc, tm, .20)
    field, vm = at(m, tm, .25)
    norm = np.linalg.norm(field[:, :, 1:], axis=2)
    in_range = (norm > 3.) & (norm < 300.)
    counts['mag_async'] = (va & vm).sum(1) < 5
    counts['mag_range'] = ~counts['mag_async'] & ((va & vm & in_range).sum(1) < 5)
    counts['mag_gravity'] = ~counts['mag_async'] & ~counts['mag_range'] & (
        np.linalg.norm((ac * (va & vm)[:, :, None]).sum(1), axis=1) <= 25.)
    np.testing.assert_array_equal(~mag[i], counts['mag_async'] | counts['mag_range'] |
                                  counts['mag_gravity'])
    return counts


def diagnose(q, pts, p, z, out, pre, y):
    i, truth = clock(q, y)
    loc = xy(y, q['origin'])
    chord = np.diff(loc[:, 0]+1j*loc[:, 1])
    current = out[i, 0]+1j*out[i, 1]
    delta = current-truth
    same = out[i, 2] == y[1:, 3]
    dt = np.diff(y[:, 0])
    shifted = np.diff(np.r_[q['ref'].item(), current])
    v = integrate(q['v'], i)
    along = delta*chord.conj()/np.maximum(abs(chord), 1.e-9)
    s = state(q, pts, p, 3)
    pos, w, *_ = history(s, i, LAG)
    nearby = (abs(pos-truth[:, None, None]) <= 5.) & (w > 0)
    now = nearby[:, 0].any(1)
    any3 = nearby.any((1, 2))
    grid = (abs(pts[:, 0]+1j*pts[:, 1]-truth[:, None]) <= 5.) & (pts[:, 2] == y[1:, 3, None])
    prev_delta = np.r_[0j, delta[:-1]]
    following = np.r_[chord[1:], 0j]
    changed = np.diff(y[:, 3]) != 0.
    r = sequence(abs(delta), same, y[1:, 0])
    r.update(before_smooth=abs(pre[i, 0]+1j*pre[i, 1]-truth),
             dt=dt, changed=changed, after_change=np.r_[False, changed[:-1]] & ~changed,
             next_change=np.r_[changed[1:], False], dist=abs(chord), step_dist=abs(v),
             travel=integrate(abs(q['v']), i), prior=np.where(s['ok'][i], abs(s['z'][i]-truth), np.inf),
             local=abs(z[i]-truth), grid=grid.any(1), top_now=now, top_history=any3,
             step_err=abs(v-chord), track_err=abs(shifted-chord),
             step_angle=offsets(chord, v), track_angle=offsets(chord, shifted),
             turn=offsets(chord, np.where(abs(following) >= 5., following, 0j)),
             residual_angle=offsets(prev_delta, delta), along=along.real, cross=abs(along.imag),
             prev_closer=abs(delta+chord) < abs(delta),
             next_closer=abs(delta-following) < abs(delta))
    return i, r


def measure(job):
    if job not in jobs():
        raise ValueError('Validation only')
    d, _, _ = record(job)
    o = inertial(job, d)
    feat = observations(job, d['t'])
    x, ok = feat['combined']
    pts, p = likelihood(models(job[0])['align'], (causal(x, d['v'], 'combined'), ok))
    q = dict(d, v=apply_guard(o, d['v'], *load_config()))
    z = isolated(q, pts, p)
    out = tracks(q, {'selected': z})['selected']
    pre = display(q, z, True)
    # The complete predictions above have no diagnostic inputs.
    with np.load(source(job), allow_pickle=False) as f:
        i, r = diagnose(q, pts, p, z, out, pre, f['POSI'])
    r.update(signals(job, d['t'], i, o, feat))
    return job[0], job[2], r
