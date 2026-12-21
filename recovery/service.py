"""One field candidate used without station- or route-specific tuning."""
from pathlib import Path
import json
import numpy as np
from tracking.filter import filter_path
from tracking.source import ROOT
from .guard import guarded

def infer(raw,obs,start,geo,model):
    """Provide only live channels, static geometry, and the first known location."""
    vertical=None
    if np.isfinite(obs['p'][0]):
        vertical=guarded(obs,geo,start[3])
    return filter_path(raw,obs,start,geo,model,sigma=3.,attitude=True,enhanced=True,
                       vertical=vertical,fallback='2022',linear=True)[0]
