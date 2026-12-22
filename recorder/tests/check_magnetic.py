"""Exercise real SessionLog archives generated from synthetic signals by SessionLogTest."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recorder.recording import iter_inputs, validate
from recorder.bridge import load_signals, load_points
from signal_match.features import magnetic
from field_turn.inertial import sense


def reject(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError("Expected invalid data or configuration to be rejected")


def test_previous(tmp):
    for name in ("test.zip", "pose.zip", "nogps.zip"):
        path = tmp / name
        with ZipFile(path) as z:
            assert "magnetic.csv" not in z.namelist()
            assert "magnetic" not in json.loads(z.read("meta.json"))["channels"]
        original = load_signals(path, include_rotation=True)
        enabled = load_signals(path, include_rotation=True, include_magnetic=True)
        assert enabled.pop("MAGN").shape == (0, 5)
        assert enabled.keys() == original.keys()
        for key in enabled:
            np.testing.assert_array_equal(enabled[key], original[key])


def test_opt_in(tmp):
    for rotate, name in ((False, "field.zip"), (True, "both.zip")):
        path = tmp / name
        with ZipFile(path) as z:
            meta = json.loads(z.read("meta.json"))
            assert meta["schema"] == "jihagil.recorder.v3"
            assert ("rotation.csv" in z.namelist()) == rotate
            assert ("rotation" in meta["channels"]) == rotate
            assert len(z.namelist()) == 8 + int(rotate)
            assert meta["channels"]["gps"]["state"] == "DISABLED"
            assert meta["channels"]["magnetic"]["state"] == "ON"
            assert z.read("magnetic.csv").splitlines()[0] == b"t_ns,recv_ns,x,y,z,accuracy"
        report = validate(path)
        assert report["stop"] == "background" and report["events"]["magnetic"] == 102
        assert report["dropped"]["magnetic"] == 9
        assert report["longest_gap_s"]["magnetic"] == .02
        assert load_points(path) == [(2.6, 2)]
        normal = load_signals(path)
        assert set(normal) == {"ACCE", "GYRO", "PRES", "GNSS"}
        assert not any(r.channel == "magnetic" for r in iter_inputs(path, include_rotation=True))
        assert not any(r.channel == "rotation" for r in iter_inputs(path, include_magnetic=True))
        reject(lambda: load_signals(path, max_age_s={"MAGN": .5}))
        with_field = load_signals(path, include_rotation=True, include_magnetic=True)
        for key in normal:
            np.testing.assert_array_equal(normal[key], with_field[key])
        assert with_field["AHRS"].shape == (100 if rotate else 0, 4)
        rows = list(iter_inputs(path, include_rotation=True, include_magnetic=True))
        assert rows == sorted(rows)
        field = [r for r in rows if r.channel == "magnetic"]
        assert len(field) == 102 and field[0].quality == -1 and field[-1].quality == 0
        m = with_field["MAGN"]
        assert m.shape == (101, 5) and m.dtype == np.float64
        np.testing.assert_allclose(m[0], [.008, 0., 12., -16., 15.])
        np.testing.assert_allclose(m[-1], [2.5, 2., -20., 30., 40.])
        assert np.all(m[:, 0] >= m[:, 1]) and np.all(np.diff(m[:, 0]) >= 0.)
        for bound, n in ((.007, 0), (.008, 100), (.499, 100), (.500, 101), (.501, 102)):
            values = load_signals(path, include_magnetic=True, max_age_s={"MAGN": bound})
            assert values["MAGN"].shape == (n, 5)

        # The five-column packet must feed the actual production research features.
        # Upright gravity and a field (12,-16,15) µT yield norm 25, vertical 15, horizontal 20.
        t = np.array([.5, 1., 1.5, 2.])
        acc, gyro = with_field["ACCE"], with_field["GYRO"]
        values, ok = magnetic(t, acc, m)
        assert ok.all()
        np.testing.assert_allclose(values[:, :3], np.tile([25., 15., 20.], (4, 1)))
        raw = sense(t, acc, gyro, m)
        assert raw["valid"].all()
        np.testing.assert_allclose(raw["mag"], values[:, :3], atol=1.e-5)
        # A late measurement must not participate before receipt.
        for end in (1., 2.):
            prefix = m[m[:, 0] <= end]
            x, ready = magnetic(t[t <= end], acc, prefix)
            np.testing.assert_array_equal(ready, ok[t <= end])
            np.testing.assert_allclose(x, values[t <= end])
        future = m[-1:].copy()
        assert future[0, 1] == 2. and future[0, 0] > 2.
        # Duplicate timestamps within the lookback in measurement time only.
        future = np.repeat(future, 10, axis=0)
        future[:, 1] = np.arange(10) / 20. + 1.55
        assert not magnetic(np.array([2.]), acc, future)[1].any()


def test_unavailable(tmp):
    for state in ("ABSENT", "FAILED", "WAIT"):
        path = tmp / ("field-" + state + ".zip")
        assert validate(path)["events"]["magnetic"] == 0
        with ZipFile(path) as z:
            assert json.loads(z.read("meta.json"))["channels"]["magnetic"]["state"] == state
        streams = load_signals(path, include_magnetic=True, include_rotation=True)
        assert streams["MAGN"].shape == (0, 5)
        assert len(streams["ACCE"]) == len(streams["AHRS"]) == 1
        assert not magnetic(np.array([.5]), streams["ACCE"], streams["MAGN"])[1].any()


def test_archive_integrity(tmp):
    src = tmp / "both.zip"
    for change in ("missing", "schema", "metadata", "disabled", "nonfinite", "future",
                   "duplicate", "accuracy", "gap", "labels"):
        out = tmp / ("mag-" + change + ".zip")
        with ZipFile(src) as z, ZipFile(out, "w") as dst:
            for name in z.namelist():
                data = z.read(name)
                if name == "magnetic.csv":
                    if change == "missing":
                        continue
                    lines = data.splitlines()
                    first = lines[1].split(b",")
                    if change == "nonfinite":
                        first[2] = b"nan"
                    elif change == "future":
                        first[0] = b"9000000"
                    elif change == "accuracy":
                        first[-1] = b"1.5"
                    lines[1] = b",".join(first)
                    if change == "duplicate":
                        lines[2] = lines[1]
                    data = b"\n".join(lines) + b"\n"
                if name == "meta.json":
                    meta = json.loads(data)
                    if change == "schema":
                        meta["schema"] = "jihagil.recorder.v2"
                    if change == "metadata":
                        del meta["channels"]["magnetic"]
                    if change == "disabled":
                        meta["channels"]["magnetic"]["state"] = "DISABLED"
                    if change == "gap":
                        meta["channels"]["magnetic"]["max_gap_ns"] += 1
                    data = json.dumps(meta)
                if change == "labels" and name in ("labels.csv", "modes.csv"):
                    data = b"not a sensor input"
                dst.writestr(name, data)
        reject(lambda: validate(out))
        if change == "labels":
            options = dict(include_rotation=True, include_magnetic=True)
            assert list(iter_inputs(src, **options)) == list(iter_inputs(out, **options))


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    test_previous(directory)
    test_opt_in(directory)
    test_unavailable(directory)
    test_archive_integrity(directory)
    print("v1/v2/v3, sensor consent, delay, archive and MAGN feature checks passed")
