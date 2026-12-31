"""Compare a trained checkpoint to its Keras oracle and to the fixed CNN-GRU."""
import argparse
from pathlib import Path
import numpy as np

from .data import HERE
from .infer import audit, weights


def verify(path):
    epoch = path.stem.split("-")[-1]
    p = weights(path)
    err = audit(p, path.with_name(f"keras-check-{epoch}.npz"))
    original = weights(HERE / "epoch-15.npz")
    if set(original) != set(p):
        raise ValueError("Different checkpoint structure")
    delta = max(float(np.max(np.abs(p[k]-v))) for k,v in original.items())
    return dict(max_keras_error=err, max_difference_vs_epoch15=delta)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    print(verify(cli.parse_args().checkpoint))
