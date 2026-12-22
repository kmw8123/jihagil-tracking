"""Local recorder ZIP to the time-ordered NumPy streams in tracking.source.

An event is usable only once received. Reference timestamps and modes are
excluded from load_signals, including when all signals are missing.
"""
from array import array
import math

import numpy as np

from .recording import iter_inputs, reference_only

_KEYS = {"acc": "ACCE", "gyro": "GYRO", "baro": "PRES", "gps": "GNSS",
         "rotation": "AHRS", "magnetic": "MAGN"}
_WIDTH = {"ACCE": 4, "GYRO": 4, "PRES": 2, "GNSS": 4, "AHRS": 4, "MAGN": 5}
_DEFAULT_AGE_S = {"ACCE": 0.5, "GYRO": 0.5, "PRES": 2.0, "GNSS": 3.0}


def load_signals(path, *, max_age_s=None, include_rotation=False, include_magnetic=False):
    """Return ACCE, GYRO [s,x,y,z], PRES [s,hPa], GNSS [s,lat,lon,accuracy_m].

    All channels share zero at recording start. The first column is
    the receipt time in seconds. Use this column for causal replay.
    include_rotation adds AHRS [s,x,y,z], or an empty (0,4) array for v1.
    include_magnetic adds MAGN [receipt_s,measurement_s,x,y,z] in microtesla,
    or an empty (0,5) array for v1/v2 or a missing sensor.
    max_age_s is a partial dictionary keyed by the enabled sensor names.
    No resampling, normalization, filling or label-dependent cropping.
    """
    limits = _DEFAULT_AGE_S.copy()
    if include_rotation:
        limits["AHRS"] = 0.5
    if include_magnetic:
        limits["MAGN"] = 0.5
    if max_age_s is not None:
        for key, value in max_age_s.items():
            if key not in limits or not math.isfinite(value) or value < 0:
                raise ValueError("Expected a known channel and a finite, nonnegative maximum delay")
            limits[key] = float(value)
    limits_ns = {k: round(v * 1e9) for k, v in limits.items()}
    data = {key: array("d") for key in limits}
    for sample in iter_inputs(path, include_rotation=include_rotation, include_magnetic=include_magnetic):
        key = _KEYS[sample.channel]
        if sample.recv_ns - sample.t_ns > limits_ns[key]:
            continue
        buf = data[key]
        buf.append(sample.recv_ns / 1e9)
        if key == "PRES":
            buf.append(sample.values[0] / 100.0)
        else:
            if key == "MAGN":
                buf.append(sample.t_ns / 1e9)
            buf.extend(sample.values)
            if key == "GNSS":
                buf.append(sample.quality)
    return {key: np.frombuffer(buf, dtype=np.float64).reshape(-1, _WIDTH[key])
            for key, buf in data.items()}


def load_points(path):
    """Scorer only. Return all (time_s, point_id) pairs in order, including revisits."""
    return [(time_ns / 1e9, int(pid)) for time_ns, pid, _kind in reference_only(path)["labels"]]
