"""Scoring only. Never combine the four replays into an inference-time route."""
import numpy as np


def passed(scores, radius=5.):
    return (scores[:, 1] == 1) & (scores[:, 0] <= radius)


def paired(scores, base):
    a, b = passed(base), passed(scores)
    both = np.isfinite(scores[:, 0]) & np.isfinite(base[:, 0])
    change = scores[both, 0] - base[both, 0]
    return {"gain": int((~a & b).sum()), "loss": int((a & ~b).sum()),
            "better_5m": int((change <= -5.).sum()), "worse_5m": int((change >= 5.).sum())}


def measure(scores, base):
    finite = np.isfinite(scores[:, 0])
    quant = np.percentile(scores[finite, 0], [50, 90]).round(3).tolist() if finite.any() else [None, None]
    return dict(pass5=int(passed(scores).sum()), pass3=int(passed(scores, 3.).sum()),
                missing=int((~finite).sum()), median_m=quant[0], p90_m=quant[1],
                **paired(scores, base))


def diagnostic(scores, bands, variants):
    """Select post-hoc *errors*, not predictions, in the band where survey was withheld."""
    n = len(scores["plain"])
    if bands.shape != (n,) or not np.isin(bands, range(4)).all():
        raise ValueError("Every reference must belong to exactly one train-defined band")
    out = {k: scores[k] for k in ("plain", "full", "full_vote")}
    for mode in variants:
        for suffix in ("", "_vote"):
            z = np.stack([scores[f"{mode}{i}{suffix}"] for i in range(4)])
            out[mode+suffix] = z[bands, np.arange(n)]
    return out


def summary(scores):
    base = scores["plain"]
    result = {k: measure(v, base) for k, v in scores.items()}
    comparisons = {k: paired(scores[k], scores["full"]) for k in ("gap", "strict") if k in scores}
    return {"references": len(base), "floor_correct": int((base[:, 1] == 1).sum()),
            "vs_plain": result, "vs_full": comparisons}


def subset(scores, mask):
    return summary({k: v[mask] for k, v in scores.items()})
