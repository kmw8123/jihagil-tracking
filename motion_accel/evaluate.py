"""Development-only diagnostics. No estimated route or sensor record is saved."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from pace_transfer.check import metric, summary
from pace_sources.wu import check
from .model import DT, optical, graph, predict


def bounds(values):
    return [round(float(min(values)), 6), round(float(max(values)), 6)]


def health(a, valid):
    return (len(valid), int((~valid).sum()), np.diff(a[:, 0]).max(),
            np.median(np.linalg.norm(a[:, 1:], axis=1)), (len(a)-1)/(a[-1,0]-a[0,0]))


def totals(rows):
    ticks, missing, gaps, norms, rates = zip(*rows)
    return dict(walks=len(rows), ticks=sum(ticks), missingTicks=sum(missing),
                maxGapS=bounds(gaps), medianNorm=bounds(norms), samplesPerS=bounds(rates))


def wu(model):
    scores = defaultdict(list)
    sensors, outages = [], []
    for a, truth, _, carry, pace in optical("val"):
        t, predicted, ok = predict(model, a)
        sensors.append(health(a, ok))
        cut = a[(a[:, 0] < 4) | (a[:, 0] >= 5)]
        tc, derivative, vc = predict(model, cut)
        check(np.array_equal(tc, t) and not vc[(tc > 4) & (tc <= 5)].any(),
              'Outage incorrectly accepted')
        np.testing.assert_array_equal(derivative[t < 4], predicted[t < 4])
        outages.append(health(cut, vc))
        for name, v, use in (("accel", predicted, ok), ("fixed", np.full(len(t), 1.1), ok),
                             ("oneSecondGap", derivative, vc)):
            for width in (5, 10, 30):
                result = metric(truth, v, use, 4*width, np.isfinite(truth))
                for key in ("all", carry, pace):
                    scores[(name, key, str(width))].append(result)
    final = {}
    for (name, key, width), rows in scores.items():
        final.setdefault(name, {}).setdefault(key, {})[width] = summary(rows)
    desktop = json.loads((Path(__file__).resolve().parents[1] / "pace_transfer" /
                          "distance.json").read_text("utf8"))["scores"]["joint"]
    for group, stats in final["accel"].items():
        for width, result in stats.items():
            for k in ("walks", "unlabelled", "n"):
                check(result[k] == desktop[group][width][k], 'Prior windows changed')
    return dict(sensors=totals(sensors), drop=totals(outages), models=final,
                previousSixAxis=desktop["all"])


def markers(stamps, xy, use, v, ok):
    # Compare the distance shown at each marker with the distance shown at the
    # previous one. A partial quarter-second at the endpoint is never credited.
    k = np.floor(stamps / DT).astype(int)
    duration = np.diff(stamps)
    check((duration > 0).all(), 'Invalid markers')
    chord = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    values = []
    missing = 0
    for i in np.flatnonzero(use[1:]):
        start, stop = k[i:i+2]
        if start < 0 or stop > len(v) or stop <= start or not ok[start:stop].all():
            missing += 1
        else:
            values.append(float(v[start:stop].sum() * DT - chord[i]))
    return values, 0, missing


def ff(model):
    errors = defaultdict(list)
    sensors = []
    intervals = []
    for a, stamps, xy, use in graph("val"):
        t, predicted, ok = predict(model, a)
        sensors.append(health(a, ok))
        intervals.extend(np.diff(stamps)[use[1:]])
        errors["accel"].append(markers(stamps, xy, use, predicted, ok))
        errors["fixed"].append(markers(stamps, xy, use, np.full(len(t), 1.1), ok))
    check(len(sensors) == 64, 'Changed development walk count')
    return dict(sensors=totals(sensors), intervalS=bounds(intervals),
                models={key: summary(rows) for key, rows in errors.items()})
