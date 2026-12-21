"""Validation only. Confirm pressure independence and streamed prefix identity."""
import numpy as np
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from tracking.source import YEAR
from .model import load_weights, infer
from .train import data


def main(w=None):
    if w is None:
        w = load_weights(YEAR)
    levels = np.array([0, 1, 2] if YEAR == "2022" else [2, 3, 4, 5, 6])
    for y, obs, missing in data("validation"):
        start = y[0, 3]
        ref = infer(obs, start, levels, w)
        assert len(ref) == len(obs["t"]) and np.isin(ref, levels).all()
        obs["X"][:, -2:] = np.nan
        obs["p"] = np.full(len(ref) + 1, 500.)
        assert np.array_equal(infer(obs, start, levels, w), ref)
        for n in (1, 30, len(ref)//2):
            prefix = {k:v[:n] for k,v in obs.items() if k != "p"}
            assert np.array_equal(infer(prefix, start, levels, w), ref[:n])
    print("Validation: valid levels, no pressure inputs, causal prefix OK", YEAR)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
        path = Path(__file__).with_name(f'linear_{YEAR}.json')
        if path.exists():
            main(json.loads(path.read_text(encoding='utf8')))
