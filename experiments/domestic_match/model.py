"""Small, auditable fixed-fold speed/heading coefficients and default inference."""
from pathlib import Path
import json

import numpy as np

from experiments.domestic.engine import Pedestrian
from .tracker import DEFAULT, estimate

WEIGHTS = Path(__file__).with_name("weights.json")
SHAPES = {"instant":9, "delayed":9, "rates":2, "supported":2, "pace":2}


def export(model, path):
    """Only the 24 shared coefficients and flags, no session metadata."""
    values = {k:np.round(getattr(model,k), 6 if k=="rates" else 9).tolist()
              for k in SHAPES if k!="supported"}
    values["supported"] = model.supported.tolist()
    Path(path).write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf8")


def load(path=WEIGHTS):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    if set(data)!=set(SHAPES):
        raise ValueError("Unexpected model parameters")
    weights = {}
    for k, length in SHAPES.items():
        a = np.asarray(data[k])
        if a.shape!=(length,) or a.dtype.kind!=("b" if k=="supported" else "f") or not np.isfinite(a).all():
            raise ValueError(f"Invalid {k}")
        weights[k] = a
    return Pedestrian(**weights)


def predict(acc, gyro, baro, t, ios, station, plans, *, model=None, mode=DEFAULT, **options):
    """Convenience entry point for the published fixed-fold model."""
    model = load() if model is None else model
    return estimate(model, acc, gyro, baro, t, ios, station, plans, mode=mode, **options)
