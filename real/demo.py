"""Fabricated traces for testing CLI wiring. They are never benchmark data."""
import argparse
from pathlib import Path

import numpy as np


def make(root):
    root.mkdir(parents=True, exist_ok=False)
    for j, split in enumerate(("train", "train", "train", "val", "test")):
        site = root / split / ("fake" + str(j))
        site.mkdir(parents=True)
        t = np.arange(321) * .5
        speed = 1.2 + .03 * j + .1 * np.sin(t / 8.)
        unit = np.exp(1j * (.1 * j + .06 * np.sin(t / 12.)))
        p = np.cumsum(speed * unit * .5)
        p -= p[0]
        raw = p * 1.025
        ix = np.arange(9, len(t), 9)
        a = np.arange(16000) / 100.
        wave = 2. * np.pi * (1.8 + .015 * j) * a
        accel = np.c_[a, np.cos(wave) * .01, np.sin(wave) * .4, 9.81 + 2.1 * np.sin(wave)]
        local = np.angle(unit)
        np.savez_compressed(site / "walk.npz", start_s=0., accel=accel, t=t,
            local=local, phase=np.ones_like(p), spin=np.diff(local, prepend=local[0]),
            yaw=t*0., mlp=.95*speed, cnn=speed, ok=t>0., gyro=t>=0.,
            context=np.tile([1.,0.,0.,0.], (len(t),1)), baro=t*0.,
            raw=raw, p=p, delay=t*0., stage7=.95*p, forward=.97*p, margin=.98*p,
            stage6=p, index=ix, z=p[ix] + np.sin(ix/10.) + 3j, acc=np.full(len(ix), 6.))
        ref = np.arange(16, len(t), 16)
        np.savez_compressed(site / "walk.labels.npz", time_s=t[ref], xy=p[ref] * 1.07)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    make(parser.parse_args().target)
