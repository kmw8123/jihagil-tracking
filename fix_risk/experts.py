"""Single-callback evidence for assessing a frozen two-station Wi-Fi fix.

The four fix columns retain the original absolute coordinates for the display.
Only the second output is a feature matrix. It contains no times, coordinates,
absolute floors, AP identifiers, site identifiers or ground truth.
"""
import numpy as np
from aihub71420 import timing

NAMES = (
    'scan', 'mapped_count', 'strong_count', 'peak_power', 'mean_power',
    'top_cos', 'cos_margin', 'cos_candidates', 'peak_score', 'total_weight',
    'peak_weight', 'confidence', 'fix_valid', 'entropy', 'effective_count',
    'floor_mass', 'other_floor_peak', 'within_3m', 'within_5m', 'spread_m',
    'rival_5m', 'rival_ratio', 'margin_5m', 'peak_radius_m',
    'shared_count', 'shared_fraction', 'power_bias', 'power_error', 'centered_error',
    'unmatched_power', 'mag_available', 'mag_residual',
    'gangnam_valid', 'ddp_valid', 'gangnam_confidence', 'ddp_confidence',
    'both_valid', 'same_floor', 'expert_distance_m', 'agree_3m', 'agree_5m',
    'peak_score_gap', 'support_overlap',
)


def _features(power, cos, loc, x, raw, avg, fix):
    # The two station regressors see exactly the same shortlist. Reconstruct
    # their fixed 3 m kernel to distinguish a broad winner from a rival mode.
    n = len(cos)
    row = np.arange(n)
    z = loc[:, :, 1] + 1j*loc[:, :, 2]
    floor = loc[:, :, 0]
    weight = (cos > 0)*np.clip(avg.reshape(cos.shape), 0., 1.)**2
    same = floor[:, :, None] == floor[:, None, :]
    delta = abs(z[:, :, None] - z[:, None, :])
    kernel = np.exp(-.5*(delta/3.)**2)*same
    density = np.einsum('ijk,ik->ij', kernel, weight)
    active = weight > 0.
    best = np.where(active, density, -1.).argmax(1)
    total = weight.sum(1)
    peak = density[row, best]
    scale = total.clip(1.e-12)
    p = weight/scale[:, None]
    local = same[row, best]
    # Center on the weighted winning cluster, not the map origin. Zero-
    # support rows have no usable distances, even if the atlas is translated.
    relative = z - z[row, best, None]
    mass = kernel[row, best]*weight
    center = (relative*mass).sum(1)/mass.sum(1).clip(1.e-12)
    dist = abs(relative - center[:, None])
    has = peak > 0.
    within = local & (dist <= 5. + 1.e-9)
    rivals = ~local | (delta[row, best] > 5. + 1.e-9)
    rival = np.where(active & rivals, density, 0.).max(1)
    floor_mass = (p*local).sum(1)
    other = np.where(active & ~local, density, 0.).max(1)
    spread = np.sqrt((p*local*dist**2).sum(1)/floor_mass.clip(1.e-12))
    attrs = x[row, best]
    mag = np.isfinite(attrs[:, 15])
    counts = power.getnnz(axis=1)
    strong = np.asarray((power >= 29.).sum(axis=1)).ravel()  # at least -75 dBm
    peak_power = power.max(axis=1).toarray().ravel()
    mean_power = np.asarray(power.sum(axis=1)).ravel()/counts.clip(1)

    a, b = [timing.estimate(cos, loc, pred) for pred in raw]
    ga, gb = np.isfinite(a[:, 0]), np.isfinite(b[:, 0])
    both = ga & gb
    agree = both & (a[:, 0] == b[:, 0])
    separation = np.where(both, np.linalg.norm(a[:, 1:3] - b[:, 1:3], axis=1), 0.)
    scores = np.clip(raw.reshape(2, *cos.shape), 0., 1.)*(cos > 0)
    q = scores**2
    q /= q.sum(2, keepdims=True).clip(1.e-12)
    columns = [
        np.ones(n), counts, strong, peak_power, mean_power,
        cos[:, 0], cos[:, 0] - (cos[:, 1] if cos.shape[1] > 1 else 0.), (cos > 0).sum(1),
        np.sqrt(weight.max(1)), total, peak, fix[:, 3], np.isfinite(fix[:, 0]),
        -(p*np.log(p.clip(1.e-12))).sum(1), has/(p*p).sum(1).clip(1.e-12),
        floor_mass, other/scale, (p*local*(dist <= 3. + 1.e-9)).sum(1), (p*within).sum(1),
        np.where(has, spread, 0.), rival/scale, rival/peak.clip(1.e-12), (peak-rival)/scale,
        np.where(has, dist[row, best], 0.),
        attrs[:, 2], attrs[:, 3], attrs[:, 8], attrs[:, 9], attrs[:, 10], attrs[:, 14],
        mag, np.where(mag, attrs[:, 15], 0.),
        ga, gb, a[:, 3], b[:, 3], both, agree, separation,
        agree & (separation <= 3. + 1.e-9), agree & (separation <= 5. + 1.e-9),
        abs(scores[0, row, best] - scores[1, row, best]), np.minimum(q[0], q[1]).sum(1),
    ]
    return np.column_stack(columns)


def compute(ev, t, stations, keys, atlas):
    """Return timing.measurements' fixes and one dense quality row per tick."""
    ticks, sel = timing.current_ticks(t, ev.t)
    fix = np.full((len(t), 4), np.nan)
    quality = np.zeros((len(t), len(NAMES)), dtype='f4')
    if not len(ticks):
        return fix, quality
    if len(stations) != 2:
        raise ValueError('Expected the Gangnam and DDP day regressors in order')
    signal = ev.signal(keys).take(sel)
    power = signal.rssi[:, atlas['slots']].tocsr()
    for sub, cos, loc, x in timing.attributes(atlas, signal):
        flat = x.reshape(-1, x.shape[-1])
        raw = np.stack([station.predict(flat) for station in stations])
        avg = np.mean(raw, axis=0)  # same order and dtype as station_transfer.mean_score
        i = ticks[sub]
        obs = timing.estimate(cos, loc, avg)
        fix[i] = obs
        quality[i] = _features(power[sub], cos, loc, x, raw, avg, obs)
    if not np.isfinite(quality).all():
        raise ValueError('Invalid scan evidence')
    return fix, quality

