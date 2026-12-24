"""Read the two IMU arrays in already registered train and development partitions only."""
import os
from pathlib import Path
import numpy as np
from . import HERE,require

SIZES={'2018':(22,15),'2019':(50,9),'2020':(78,13),'2022':(89,24),'2025':(72,2)}
SPLITS=('train','validation')


def path(root,site,split,i):
    require(site in SIZES and split in SPLITS and type(i) is int and
            i in range(SIZES[site][SPLITS.index(split)]),'Expected an authorized development record')
    folder=(root/'heldout_sources' if site=='2018' else root)/site/split
    p=folder/f'{split}-{i:03}.npz'
    require(root.is_absolute() and root.resolve()==root and not root.is_relative_to(HERE.parent)
            and p.resolve()==p and p.is_file(),'Need the private IPIN motion cache')
    return p


def source():
    require('JIHAGIL_DATA' in os.environ,'Set JIHAGIL_DATA to the private sensor cache')
    root=Path(os.environ['JIHAGIL_DATA']).resolve()
    def open_record(file):
        def load(channel):
            require(channel in ('ACCE','GYRO'),'IMU only')
            with np.load(file,allow_pickle=False) as f:
                return f[channel]
        return load
    return {role:[open_record(path(root,s,role,i))
               for s,size in SIZES.items() for i in range(size[k])] for k,role in enumerate(SPLITS)}
