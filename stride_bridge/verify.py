"""Compare the original FF_p1 Python estimator with the offline JS adapter."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
from graph_walker import freeze
from graph_walker.data import load_development
from graph_walker.pace import prepare, speed
from .packing import check, export

HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / "graph_walker" / "freeze.json"


def forward(path, inputs):
    pipe = np.ascontiguousarray(inputs, dtype="<f8")
    check(pipe.ndim == 2 and pipe.shape[1] == 26 and len(pipe), "invalid replay matrix")
    with subprocess.Popen(["node", str(HERE / "replay.mjs"), str(path)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        data, _ = proc.communicate(input=pipe.tobytes())
        check(proc.returncode == 0, "JS inference failed")
    check(len(data) == len(pipe) * 24, "unequal result counts")
    return np.frombuffer(data, dtype="<f8").reshape(-1, 3)


def examples(model, values):
    t, x, _, ok, _ = values
    check(x.shape == (len(t), 24) and len(t) > 0, "feature shape")
    check(np.array_equal(t, np.arange(1, len(t) + 1) * .25), "clock")
    check(np.isfinite(x).all(), "non-finite prepared feature")
    raw = model.predict(x)
    filtered = speed(values, model)
    state = np.where(ok, np.where(x[:, 0] < .14, 1, 2), 0)
    check(np.all(filtered[state != 2] == 0.), "unreliable frame advanced")
    begin = np.zeros(len(t))
    begin[0] = 1
    return np.column_stack((x, ok, begin)), np.column_stack((raw, filtered, state))


def compare(path, cases):
    inputs = np.vstack([v[0] for v in cases])
    expected = np.ascontiguousarray(np.vstack([v[1] for v in cases]), dtype="<f8")
    got = forward(path, inputs)
    check(expected.shape == got.shape, "shape")
    delta = np.abs(got - expected)
    different = np.count_nonzero(expected.view("<u8") != got.view("<u8"), axis=0)
    counts = np.bincount(expected[:, 2].astype(int), minlength=3)
    check(not different.any(), "bitwise mismatch in raw speed, filtered speed or status")
    return {"walks": len(cases), "ticks": len(inputs), "missing": int(counts[0]),
            "stopped": int(counts[1]), "moving": int(counts[2]),
            "different": different.tolist(), "maxAbsError": delta.max(axis=0).tolist()}


def synthetic(model):
    # The two neighbours are identical after float32 conversion; the stop filter
    # must see the float64 input. Repeat the sequence across a walk boundary.
    a = np.array([.24, 0, np.nextafter(.14, 0.), .14, .3, np.nextafter(.14, 1.), .9, .45])
    ok = np.array([True, False, True, True, False, True, True, True])
    x = np.zeros((len(a), 24))
    x[:, 0] = a
    return examples(model, (.25 * np.arange(1, len(a) + 1), x, None, ok, None))


def run(create=False):
    # frozen() calls train_one() on FF_p1 and checks both the code and weights.
    lock = json.loads(LOCK.read_text("utf8"))
    check(lock["setup"]["training"] == 1 and lock["setup"] == freeze.settings(), "source drift")
    model = freeze.frozen()
    check(freeze.digest(model) == lock["weights"], "unexpected regressor")
    path, summary = export(model, create)
    cases = [examples(model, prepare(obs)) for _, obs, _ in load_development()]
    check(len(cases) == 42, "expected 42 FF_p1 sessions")
    result = {"model": summary, "intervalMs": 250, "area": "FF_p1",
              "measured": compare(path, cases), "boundary": compare(path, [synthetic(model)] * 2),
              "source": {}}
    for f in ("packing.py", "verify.py", "replay.mjs", "live.mjs", "../graph_walker/freeze.json"):
        result["source"][f] = sha256((HERE / f).read_text(encoding="utf8").encode()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true", help="create the local binary only when absent")
    parser.add_argument("--record", action="store_true", help="create the aggregate report once")
    args = parser.parse_args()
    report = run(args.export)
    print(report["model"], report["measured"], report["boundary"])
    dest = HERE / "agreement.json"
    if args.record:
        with dest.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    else:
        check(json.loads(dest.read_text("utf8")) == report, "aggregate record mismatch")


if __name__ == "__main__":
    main()
