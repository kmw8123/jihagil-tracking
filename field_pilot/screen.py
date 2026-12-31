"""Offline review of relative-height labels, independent of the live estimator.

The short pressure screen in the recorder converter is useful for sharp changes.
Here we also look for sustained disagreement across a large fraction of a floor.
These are quality-control heuristics, not predictions of the conveyance or floor.
"""
import numpy as np

from recorder.trajectory.align import interpolate
from recorder.trajectory.io import S


# Accommodate the roughly 1 Hz iOS stream but do not span missing seconds.
MAX_PRESSURE_GAP_NS = int(1.6 * S)
HORIZONS_S = (8, 12, 20, 32)
MIN_DIFFERENCE_M = 2.0


def _continuous_intervals(stamps, pressure, camera_z):
    """Scan one contiguous run at a common 1 s cadence, returning closed intervals."""
    if stamps[-1] - stamps[0] < min(HORIZONS_S) * S:
        return []
    # Same scale-height convention as recorder.trajectory.windows. The arbitrary
    # pressure and AR origins cancel in differences. Each sample is paired with
    # the camera height at its measurement time *before* reducing the rate.
    residual = -8434.0 * np.log(pressure / pressure[0]) - (camera_z - camera_z[0])
    # A centered median on each one-second bin suppresses short pressure spikes.
    # Interpolate only within this run, including sparse 1 Hz streams.
    edges = np.arange(stamps[0] + S // 2, stamps[-1] + 1, S, dtype=np.int64)
    cut = np.r_[0, np.searchsorted(stamps, edges), len(stamps)]
    bins = [(int(np.median(stamps[a:b])), float(np.median(residual[a:b])))
            for a, b in zip(cut, cut[1:]) if b > a]
    bt, bz = zip(*bins)
    grid = np.arange(bt[0], bt[-1] + 1, S, dtype=np.int64)
    z = np.interp(grid, bt, bz)
    intervals = []
    for width in HORIZONS_S:
        if len(grid) <= width:
            continue
        # A single step in pressure or an AR reset cannot alone pass all four
        # quarters. Each must contribute >= 10% in the same direction.
        n = len(grid) - width
        knots = np.stack([z[j:j+n] for j in range(0, width+1, width//4)])
        delta = knots[-1] - knots[0]
        consistent = np.diff(knots, axis=0) * np.sign(delta) >= .10 * np.abs(delta)
        hits = (np.abs(delta) >= MIN_DIFFERENCE_M) & consistent.all(axis=0)
        for j in np.flatnonzero(hits):
            intervals.append((int(grid[j]), int(grid[j+width])))
    # Do not merge across tracking or pressure boundaries.
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def suspect_intervals(data, t, xyz, ids):
    """Suggest weak-label exclusions as (start_ns, end_ns) pairs.

    Pass io.read's sensor dictionary and the first three outputs of
    segment_poses. Empty results mean no sustained conflict was detected,
    not that the records are validated. Never feed this offline mask to a
    live model or silently remove such intervals from its evaluation.
    """
    samples = data.get("baro")
    if samples is None or len(samples) < 2 or len(t) < 2:
        return []
    stamps = samples[:, 0].astype(np.int64)
    pressure = samples[:, 2]
    poses, segment = interpolate(t, xyz, ids, stamps)
    usable = (segment >= 0) & np.isfinite(poses[:, 2]) & np.isfinite(pressure) & (pressure > 0.)
    dt = np.diff(stamps)
    joined = (usable[:-1] & usable[1:] & (segment[1:] == segment[:-1])
              & (dt > 0) & (dt <= MAX_PRESSURE_GAP_NS))
    starts = np.flatnonzero(usable & np.r_[True, ~joined])
    ends = np.flatnonzero(usable & np.r_[~joined, True]) + 1
    intervals = []
    for a, b in zip(starts, ends):
        intervals.extend(_continuous_intervals(stamps[a:b], pressure[a:b], poses[a:b, 2]))
    return intervals
