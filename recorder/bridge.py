"""Local recorder ZIP to the time-ordered NumPy streams in tracking.source.

An event is usable only once received. Reference timestamps and modes are
excluded from load_signals, including when all signals are missing.
"""
from array import array
import math

import numpy as np

from .recording import iter_inputs, reference_only

_KEYS = {"acc": "ACCE", "gyro": "GYRO", "baro": "PRES", "gps": "GNSS", "rotation": "AHRS"}
_DEFAULT_AGE_S = {"ACCE": 0.5, "GYRO": 0.5, "PRES": 2.0, "GNSS": 3.0}


def load_signals(path, *, max_age_s=None, include_rotation=False):
    """Return ACCE, GYRO [s,x,y,z], PRES [s,hPa], GNSS [s,lat,lon,accuracy_m].

    All channels share zero at recording start. Time in seconds is the
    arrival timestamp, never the (possibly delayed) sensor timestamp.
    include_rotation adds AHRS [s,x,y,z], or an empty (0,4) array for v1.
    max_age_s is a partial dictionary keyed by the enabled sensor names.
    No resampling, normalization, filling or label-dependent cropping.
    """
    limits = _DEFAULT_AGE_S.copy()
    if include_rotation:
        limits["AHRS"] = 0.5
    if max_age_s is not None:
        for key, value in max_age_s.items():
            if key not in limits or not math.isfinite(value) or value < 0:
                raise ValueError("Expected a known channel and a finite, nonnegative maximum delay")
            limits[key] = float(value)
    limits_ns = {k: round(v * 1e9) for k, v in limits.items()}
    data = {key: array("d") for key in limits}
    for sample in iter_inputs(path, include_rotation=include_rotation):
        key = _KEYS[sample.channel]
        if sample.recv_ns - sample.t_ns > limits_ns[key]:
            continue
        buf = data[key]
        buf.append(sample.recv_ns / 1e9)
        if key == "PRES":
            buf.append(sample.values[0] / 100.0)
        else:
            buf.extend(sample.values)
            if key == "GNSS":
                buf.append(sample.quality)
    return {key: np.frombuffer(buf, dtype=np.float64).reshape(-1, 2 if key == "PRES" else 4)
            for key, buf in data.items()}


def load_points(path):
    """Scorer only. Return all (time_s, point_id) pairs in order, including revisits."""
    return [(time_ns / 1e9, int(pid)) for time_ns, pid, _kind in reference_only(path)["labels"]]
