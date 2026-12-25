"""Secondary diagnostics of the same six pilot trials. No model scoring or time correction."""
import json
import numpy as np
from pace_sources.tolife import pilot
from .evaluate import bounds
from .model import features
from .run import save


def check_edges():
    signed = []
    areas, edge_bias, edge_std = [], [], []
    total = low_std = would_move = negative_trials = quiet_pairs = 0
    for row in pilot():
        a = row.acceleration
        t, x, ok = features(a)
        rt, rv = row.reference.T
        if np.any(rv < 0):
            negative_trials += 1
        signed.extend(rv[rv < 0])
        areas.append(float(np.trapezoid(np.maximum(0, -rv), rt)))
        quiet = []
        for keep in (t <= 5, t > t[-1] - 5):
            selected = keep & ok
            total += int(selected.sum())
            quiet_now = selected & (x[:, 1] < .10)
            low_std += int(quiet_now.sum())
            would_move += int((quiet_now & (x[:, 0] >= .14)).sum())
            quiet.append(quiet_now.sum() >= .90*keep.sum())
            edge_std.append(float(np.median(x[selected, 1])))
            edge_bias.append(float(np.median(x[selected, 0])))
        quiet_pairs += int(all(quiet))
    return dict(negativeTrials=negative_trials, negativeSpeedMps=bounds(signed) if signed else [],
                negativeAreaM=bounds(areas), edgeTicks=total, lowVarianceTicks=low_std,
                passesMotionCutDespiteLowVariance=would_move, lowVarianceBothEnds=quiet_pairs,
                medianMeanAbsoluteResidual=bounds(edge_bias), medianNormStd=bounds(edge_std))


if __name__ == "__main__":
    result = check_edges()
    save("edges.json", result)
    print(json.dumps(result))
