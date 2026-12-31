"""Frozen, distance-only replay of a walk.v2 recording on the model's 2 Hz clock.

Both recorders already write device-frame specific force including gravity in
m/s², angular velocity in rad/s and pressure in hPa. The iOS recorder applies
-9.80665 to Core Motion acceleration and converts kPa to hPa at capture.
Do not negate, rotate to AR world coordinates or subtract gravity here.
"""
from functools import lru_cache

import numpy as np

from recorder.trajectory.io import S
from recorder.trajectory.windows import _held
from inertial import data as cnn
from inertial.infer import Stream, weights
from inertial import gait


@lru_cache(maxsize=1)
def _params():
    # Use the pure CNN-GRU arm, not the separate 50:50 MLP blend.
    path = cnn.HERE / "epoch-15.npz"
    if cnn.sha(path) != "c6dfc5582f1d9e724ee9ceb7e1e2f9f8886ee5abb2d00dd2b6e8382bc6777c11":
        raise ValueError("Unexpected CNN-GRU weights")
    return weights(path)


def _arrival(samples, stop_ns):
    """Convert monotonically measured samples to a one-clock, as-received stream."""
    keep = (samples[:, 1] <= stop_ns) & (samples[:, 1] - samples[:, 0] <= .16 * S)
    rows = samples[keep]
    # Discard late callbacks that would roll the measurement clock backwards.
    order = np.argsort(rows[:, 1], kind="stable")
    rows = rows[order[order == np.maximum.accumulate(order)]]
    return np.column_stack((rows[:, 1] / S, rows[:, 2:]))


def _pressure(samples, ticks_ns, platform):
    # Same 12-point trailing median as tracking.motion.median_pressure, using
    # the recorder's two clocks instead of treating callback delay as zero.
    grid = ticks_ns[:, None] - np.arange(12) * (S // 5)
    ios = platform == "ios"
    p, valid = _held(samples, grid.ravel(), 4. if ios else 1.,
                     max_receipt_age=1.5 if ios else None)
    values = np.where(valid, p[:, 0], np.nan).reshape(grid.shape)
    ok = np.isfinite(values).any(axis=1)
    med = np.full(len(grid), np.nan)
    med[ok] = np.nanmedian(values[ok], axis=1)
    return med


def replay(data, duration_ns, platform, *, params=None):
    """Input is the first return value of recorder.trajectory.io.read.

    Each speed at time t describes (t-0.5, t]. Index zero is the origin.
    Distances are cumulative horizontal arc length, not endpoint displacement.
    A missing IMU frame contributes zero and valid=False, never a free hit.
    Only complete half-seconds are emitted. No position, map, label, heading
    reference or camera stream is read. Each call starts a fresh GRU.
    """
    if platform not in ("android", "ios") or duration_ns < S // 2:
        raise ValueError("Expected Android or iOS and at least one half-second")
    ticks_ns = np.arange(duration_ns // (S // 2) + 1, dtype=np.int64) * (S // 2)
    acc = _arrival(data["acc"], ticks_ns[-1])
    gyro = _arrival(data["gyro"], ticks_ns[-1])
    # The original encoder derives its end time from the longest stream. A
    # clock-only entry keeps trailing dropouts visible. An expired gyro entry
    # prevents automatic substitution of a missing gyro with zero-rate data.
    raw = dict(ACCE=acc, GYRO=gyro if len(gyro) else np.array([[-2., 0., 0., 0.]]),
               PRES=np.empty((0, 2)), clock=np.array([[ticks_ns[-1] / S]]))
    w = cnn.features(raw)
    w["p"] = _pressure(data["baro"], ticks_ns, platform)
    features = cnn.encode(w, raw)
    # Presence of a sensor must not be inferred from a future callback.
    features[:, -1] = w["t"] >= (gyro[0, 0] if len(gyro) else np.inf)
    pred = Stream(_params() if params is None else params).step(features)[:, 0].astype(float)
    speed = np.r_[0., np.where(w["valid"], pred, 0.)]
    distance = np.cumsum(speed * .5)
    # Stage 12 uses only |p(t)-p(t-1)|. Supplying scalar path length instead
    # of complex positions therefore needs no external heading estimate.
    adjusted = gait.predict(acc, 0., distance)
    return dict(t_s=ticks_ns / S, valid=np.r_[True, w["valid"]],
                speed_mps=speed, distance_m=distance,
                gait_speed_mps=adjusted["speed"],
                gait_distance_m=np.cumsum(.5 * adjusted["speed"]),
                cadence_hz=adjusted["cadence"], stride_m=adjusted["stride"],
                gait_confidence=adjusted["confidence"],
                pressure_valid=np.isfinite(w["p"]))
