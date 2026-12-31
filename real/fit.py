"""Train the two regressors and candidate selector on training buildings only."""
import numpy as np

from . import model, motion, rank, stride


def fit(rows):
    """A replayable rows() iterator yields (building, features, peaks, ix, xy)."""
    spans, buildings, pace = [], [], []
    for site, a, peaks, ix, y in rows():
        portion, names = motion.endpoints(a, ix, y)
        for segment in portion:
            spans.append(segment)
            buildings.extend([site] * len(segment[1]))
        pace.append((site, a["p"], peaks, ix, y))
    sites = sorted(set(buildings))
    if len(sites) < 3 or set(sites) != {r[0] for r in pace}:
        raise ValueError("Need at least three train buildings with usable motion labels")
    pack = (*[np.concatenate(x) for x in zip(*spans)], np.array(buildings), names)
    unsighted = {s: motion.models(pack, [u for u in sites if u != s])[0] for s in sites}
    stride_fit = stride.train(pace)
    # Generate every training row with motion coefficients learned elsewhere.
    parts, groups = [], []
    for site, a, _, ix, y in rows():
        z, x, labels = model.candidates(a, unsighted[site], query=ix)
        parts.append((x, z, y))
        groups.extend([site] * len(y))
    x, z, y = [np.concatenate(v) for v in zip(*parts)]
    del parts
    net, _ = rank.train(x, z, y, np.asarray(groups), labels, rank.CFG)
    net["beta"] = motion.models(pack, sites)[0]
    return net, dict(model.POPULATION, beta=stride_fit["beta"])
