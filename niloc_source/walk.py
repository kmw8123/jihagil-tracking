"""Training-only Android streams for tracking.motion. Keep XY out of inference."""
import numpy as np

from .acquire import path, targets
from .source import require

HZ = 200


def _read(site, ordinal):
    import h5py
    rows = targets(site)
    require(1 <= ordinal <= len(rows), "Training record outside audited selection")
    file = path(site, ordinal)
    require(file.stat().st_size == rows[ordinal - 1]["size"], "Incorrect training file size")
    return h5py.File(file, "r")


def timeline(record):
    t = np.asarray(record["synced/time"], dtype=np.float64)
    require(t.ndim == 1 and len(t) >= 2 and np.isfinite(t).all(), "Malformed time")
    t = t - t[0]
    require(np.max(abs(t - np.arange(len(t)) / HZ)) < 0.0001, "Not a regular 200 Hz recording")
    return t


def matrix(record, name, n, columns):
    v = np.asarray(record[name], dtype=np.float64)
    require(v.shape == (n, columns) and np.isfinite(v).all(), "Invalid field " + name)
    return v


def rotation_xyz(wxyz):
    """Device to world. Store only xyz with a nonnegative implicit scalar."""
    norm = np.linalg.norm(wxyz, axis=1, keepdims=True)
    require(np.max(abs(norm - 1)) < .02, "Not a rotation vector")
    return np.where(wxyz[:, :1] < 0, -1., 1.) * wxyz[:, 1:] / norm


def encode_channels(record):
    t = timeline(record)
    rv = rotation_xyz(matrix(record, "synced/rv", len(t), 4))
    return dict(
        ACCE=np.column_stack((t, matrix(record, "synced/acce", len(t), 3))),
        GYRO=np.column_stack((t, matrix(record, "synced/gyro", len(t), 3))),
        AHRS=np.column_stack((t, rv)),
        PRES=np.empty((0, 2)),
    )


def channels(site, ordinal):
    with _read(site, ordinal) as f:
        return encode_channels(f)


def reference(record):
    """Measured t,x,y each second, row zero is the known start, never scored."""
    t = timeline(record)
    xy = matrix(record, "computed/aligned_pos", len(t), 2)
    return np.column_stack((t[::HZ], xy[::HZ]))


def training_labels(site, ordinal):
    with _read(site, ordinal) as f:
        return reference(f)
