"""Swappable tracker. No reference path, label times or destination are inputs."""
import json
from pathlib import Path
import numpy as np
from map_engine import Engine
from map_core import FOLDS


def refitted(root, site):
    p=Path(root)/site
    cfg=json.loads((p/'choices.json').read_text(encoding='utf8'))
    if cfg['held_out']!=site or any(cfg[k]!=FOLDS[site][k] for k in ['train','valid']):
        raise ValueError('Station split mismatch')
    weights=[]
    for kind in ['gait','intake']:
        with np.load(p/(kind+'.npz'),allow_pickle=False) as z:
            weights.append(dict(z))
    return (*weights,cfg)


class Tracker:
    def __init__(self, site, graph, cfg):
        allowed={'threshold','use_intake','use_gait','weights'}
        if set(cfg)-allowed:
            raise ValueError('Unknown keys: '+str(set(cfg)-allowed))
        self.flags={k:cfg.get(k,True) for k in ('use_intake','use_gait')}
        if not all(isinstance(v,bool) for v in self.flags.values()):
            raise TypeError('Use true/false for feature flags')
        w=refitted(cfg['weights'],site) if 'weights' in cfg else None
        self.model=Engine(site,graph,threshold=cfg.get('threshold'),weights=w)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.model.close()

    def track(self,t,raw,obs,pressure,start_floor,steps):
        return self.model.track(t,raw,obs,pressure,start_floor,steps,**self.flags)
