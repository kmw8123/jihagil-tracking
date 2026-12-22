"""Tyrex A/B development check of signed changes in phone travel direction.

Only IMU streams enter predict. The published clock shift aligns timestamps,
and optical trajectories score the result afterwards. No initial heading,
carriage label, camera, route, training or participant-specific coefficients.
This transfers gyro._bias, not the full handheld UAH tracker. These short
indoor runs cannot establish floor, global heading or position accuracy.
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial.transform import Rotation

from carry_evidence import running as ref
from field_turn.inertial import prefix
from .gyro import _bias


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def predict(acc, gyro):
    """Compute one signed turn per pair of successive one-second intervals.

    Both clocks use seconds. Sensor rows are time, x, y, z. Unlike the
    handheld screen-top derivative, all three axes contribute, so the phone
    may also be upright. Changes in grip can still look like travel turns.
    """
    for stream in (acc, gyro):
        if (stream.ndim != 2 or stream.shape[1] != 4 or len(stream) < 2
                or not np.isfinite(stream).all() or stream[0, 0] > 0
                or np.any(np.diff(stream[:, 0]) <= 0)
                or np.any(np.diff(stream[:, 0]) > .025)):
            raise ValueError("Expected continuous native IMU samples")
    end = int(min(acc[-1, 0], gyro[-1, 0]))
    if end < 4:
        raise ValueError("Need a complete four-second calibration window")
    ticks = np.arange(1, 2*end+1) * .5
    t = gyro[:, 0]
    take = (t > 0) & (t <= end)
    dt = np.diff(t.clip(min=0), prepend=0)[take]
    omega = (.5 * (gyro[1:, 1:] + gyro[:-1, 1:]))[take[1:]]
    r = prefix(Rotation.from_rotvec(omega * dt[:, None]).as_matrix())
    idx = ticks.searchsorted(t[take])

    def total(x):
        if x.ndim == 2:
            return np.column_stack([total(col) for col in x.T])
        return np.bincount(idx, weights=x*dt, minlength=len(ticks))

    # Integrate in native gyro time. Never interpolate from later acc rows.
    a = acc[acc[:, 0].searchsorted(t[take], side="right")-1, 1:]
    span = total(np.ones(len(dt)))
    gravity = total((r @ a[..., None])[..., 0])
    # A trailing three-second average in a common gyro frame reduces the
    # effect of alternating pocket swings without using future readings.
    avg = np.cumsum(np.column_stack([gravity, span]), axis=0)
    avg[6:] -= avg[:-6].copy()
    g = avg[:, :3] / avg[:, 3, None]
    norm = np.linalg.norm(g, axis=1)
    up = g / norm[:, None].clip(1.e-8)
    if norm[0] < 1.e-6:
        raise ValueError("No initial vertical reference")
    rate = ((r @ omega[..., None])[..., 0] * up[idx]).sum(1)
    mean = total(rate) / span
    variance = (total(rate**2)/span - mean**2).clip(0.)
    usable = (norm > 5.) & (norm < 16.) & (span > .30) & (span < .70)
    bias = _bias(mean, span, variance, usable)

    # Level each completed half second back to the first gravity axis.
    # The horizontal basis is arbitrary and cancels in the signed turn.
    initial = up[0]
    east = np.cross(initial, np.eye(3)[np.argmin(abs(initial))])
    east /= np.linalg.norm(east)
    basis = east + 1j*np.cross(initial, east)
    axis = np.cross(up, initial)
    length = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(length, up @ initial)
    level = Rotation.from_rotvec(axis * (angle/length.clip(1.e-9))[:, None])
    matrix = total(r.reshape(-1, 9)).reshape(-1, 3, 3)
    axes = np.einsum("i,tij,tjk->tk", basis, level.as_matrix(), matrix)

    def turns(adjust):
        phase = np.exp(-1j * (np.cumsum(adjust) - .5*adjust))
        h = (axes * phase[:, None]).reshape(end, 2, 3).sum(axis=1)
        change = (h[1:] * h[:-1].conj()).sum(axis=1)
        if np.any(abs(change) < 1.e-8):
            raise ValueError("Unresolved rotation")
        return np.angle(change)

    return dict(native=turns(np.zeros_like(span)), calibrated=turns(bias*span),
                bias=bias)


def metrics(pred, target):
    """Both arguments are signed radians. A reversed turn counts as an error."""
    diff = np.degrees(np.angle(np.exp(1j*(pred-target))))
    return dict(mae_deg=ref.rounded(abs(diff).mean()),
                p90_deg=ref.rounded(np.percentile(abs(diff), 90)),
                within_15=int((abs(diff) <= 15).sum()))


def score(prediction, position, valid):
    # Fixed non-overlapping pairs after two seconds. Measure horizontal
    # phone velocity direction only where each optical chord is >= 0.5 m.
    n = min(len(prediction["native"])+1, (len(position)-1)//ref.HZ)
    start = np.arange(2, n-1, 2)
    z = position[:, 0] + 1j*position[:, 1]

    def reference(shift):
        ix = start[:, None]*ref.HZ + np.arange(2*ref.HZ+1) + shift
        seen = (ix[:, -1] < len(z)) & (ix[:, 0] >= 0)
        ix = ix.clip(0, len(z)-1)
        a, b = np.diff(z[ix[:, ::ref.HZ]], axis=1).T
        ok = seen & valid[ix].all(1) & (abs(a) >= .5) & (abs(b) >= .5)
        return ok, np.angle(b*a.conj())

    masks, targets = zip(*(reference(s) for s in (-3, 0, 3)))
    keep = masks[1]
    common = np.logical_and.reduce(masks)
    if not common.any():
        raise ValueError("No usable optical turns")
    scores = {}
    for key in ("straight", "native", "calibrated"):
        y = np.zeros(len(start)) if key == "straight" else prediction[key][start]
        scores[key] = metrics(y[keep], targets[1][keep])
        scores[key]["shift_mae_deg"] = [metrics(y[common], v[common])["mae_deg"]
                                         for v in targets]
    return dict(pairs=int(keep.sum()), excluded=int((~keep).sum()),
                common_shift_pairs=int(common.sum()), scores=scores,
                half_seconds=len(prediction["bias"]),
                nonzero_bias=int(np.count_nonzero(prediction["bias"])),
                max_abs_bias_deg_s=ref.rounded(np.degrees(abs(prediction["bias"])).max()))


def session(i):
    if i not in range(4):
        raise ValueError("Only Tyrex A and B are development data")
    cache = Path(os.environ.get("JIHAGIL_DATA",
                 ROOT.parent/"station-guide/research/tracking-95-cache"))/"carry-evidence01"
    manifest = json.loads((ref.HERE/"manifest.json").read_text("utf8"))
    paths = []
    for key in ref.FILES:
        path = cache/f"run{i}-{key}"
        if (not path.resolve().is_relative_to(cache.resolve()) or
                [path.stat().st_size, ref.digest(path)] != manifest[path.name]):
            raise ValueError("Unexpected local source")
        paths.append(path)
    acc, gyro = map(np.loadtxt, paths[1:3])
    shift = float(np.loadtxt(paths[3]))
    acc[:, 0] += shift
    gyro[:, 0] += shift
    pred = predict(acc, gyro)
    cut = len(pred["bias"])//4
    early = predict(acc[acc[:, 0] < cut+.1], gyro[gyro[:, 0] < cut+.1])
    for k, value in early.items():
        np.testing.assert_allclose(pred[k][:len(value)], value, rtol=0, atol=1.e-9)

    # Read the optical record only after the entire estimate is fixed.
    content = loadmat(paths[0], simplify_cells=True)
    meta, = [v for k, v in content.items() if not k.startswith("_")]
    if meta["FrameRate"] != ref.HZ:
        raise ValueError("Unexpected optical clock")
    body = meta["RigidBodies"]
    pos, rot = body["Positions"].T/1000., body["Rotations"].T
    valid = np.isfinite(pos).all(1) & np.isfinite(rot).all(1)
    if i == 3:  # author-declared invalid B hand interval
        valid[36*ref.HZ:int(47.5*ref.HZ)+1] = False
    jumps = np.linalg.norm(np.diff(pos, axis=0), axis=1) > .20
    valid[:-1] &= ~jumps
    valid[1:] &= ~jumps
    if not ref.sync(rot, valid, gyro, 0.)["usable"]:
        raise ValueError("Unreliable clock alignment")
    return score(pred, pos, valid)


def version():
    return {name:ref.digest(ROOT/name) for name in
            ("outage/carry.py", "outage/gyro.py", "field_turn/inertial.py",
             "carry_evidence/running.py", "carry_evidence/manifest.json")}


def main():
    source = version()
    rows = {("A" if i < 2 else "B")+"_"+ref.MODES[i % 2]:session(i) for i in range(4)}
    if source != version():
        raise RuntimeError("Source changed")
    result = dict(source=source, revision=ref.REV, split="development A/B",
                  reference_shifts_ms=[-50, 0, 50], sessions=rows)
    path = HERE/"carry.json"
    if path.exists():
        if json.loads(path.read_text("utf8")) != result:
            raise ValueError("Result drift")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                        encoding="utf8", newline="\n")
    for k, row in rows.items():
        print(k, row["pairs"], row["excluded"], row["nonzero_bias"],
              {m:s["mae_deg"] for m,s in row["scores"].items()})


if __name__ == "__main__":
    main()
