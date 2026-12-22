"""Train-only spatial omissions, with optional removal of nearby temporal context."""
import numpy as np

ZONES = range(4)
BUFFER = 5.0


def split(points):
    """Quartiles of the largest horizontal span, over signal-supported training anchors."""
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid survey catalogue")
    axis = int(np.argmax(np.ptp(points[:, :2], axis=0)))
    bounds = np.r_[-np.inf, np.quantile(points[:, axis], [.25, .50, .75]), np.inf]
    if not (np.diff(bounds) > 0).all():
        raise ValueError("Empty survey band")
    return axis, bounds


def zone_of(points, layout):
    axis, bounds = layout
    return np.searchsorted(bounds[1:-1], points[:, axis], side="right")


def keep(points, layout, zone):
    if zone not in ZONES:
        raise ValueError("Unknown band")
    axis, bounds = layout
    x = points[:, axis]
    return (x < bounds[zone] - BUFFER) | (x > bounds[zone + 1] + BUFFER)


def clean_context(times, marker_times, allowed):
    """Also exclude brackets of the history interval; training only, never inference."""
    if len(marker_times) != len(allowed) or not len(marker_times) or (np.diff(marker_times) < 0).any():
        raise ValueError("Invalid training reference clock")
    start = np.maximum(marker_times.searchsorted(times - 32., side="left") - 1, 0)
    end = np.minimum(marker_times.searchsorted(times + 2., side="right") + 1, len(allowed))
    rejected = np.cumsum(np.r_[0, ~np.asarray(allowed, bool)])
    return rejected[start] == rejected[end]
