"""Fit site evidence or predict without any evaluation reader."""
from dataclasses import dataclass
import hashlib
import re
import numpy as np
import cv2
from . import (survey as sv, calibration, convert, landings, odometry,
               plan, radio, run, signals)


@dataclass(repr=False)
class Bank:
    site: object
    trained: tuple
    factor: tuple
    diagram: object
    cores: np.ndarray
    wireless: radio.Model


def train():
    cv2.setNumThreads(1)
    with sv.data() as archive:
        site = sv.fit(archive)
        origin = site.g['origin']
        diagram = plan.build(archive,origin)
        cores = landings.symbols(archive,diagram,origin)
    return Bank(site, sv.models(), calibration.fit(), diagram, cores, radio.fit(origin))


def describe(bank):
    # Persist model identity and aggregate counts only.
    h = hashlib.sha256()
    def add(x):
        a = np.ascontiguousarray(x)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    add(bank.factor)
    add(bank.cores)
    add(bank.wireless.x)
    add(bank.wireless.z)
    add(bank.wireless.floor)
    net = bank.wireless.net
    add(net._baseline_prediction)
    for trees in net._predictors:
        for tree in trees:
            for field in tree.nodes.dtype.names:
                add(tree.nodes[field])
    for layer in bank.diagram.layers.values():
        add(layer.raster)
    return dict(survey=bank.site.info, cores=len(bank.cores),
                pairs=bank.wireless.count, scans=len(bank.wireless.x),
                features=net.n_features_in_, angle_deg=round(float(np.rad2deg(bank.factor[1])),4),
                stride_scale=round(bank.factor[0],5), fingerprint=h.hexdigest())


def predict(bank, sensor, start):
    site = bank.site
    w = sv.inputs(site,sensor,start)
    controls,_ = sv.prior(site,w,bank.trained)
    query = {k:w[k] for k in ('t','start','origin','s','pressure','gps')}
    query['height'] = site.g['height']
    clean = convert.query(sensor)
    imu = calibration.apply(odometry.motion(clean,w['t'],w['v']),bank.factor)
    events = radio.observe(bank.wireless,signals.capture(clean,w['t']))
    paths = run.replay(query,controls,imu,bank.diagram,events,bank.cores)
    return w['t'],paths


def cut(blob, end):
    # Keep only raw receipts that have reached the application.
    lines = re.finditer(rb'^(?:ACCE|GYRO|AHRS|MAGN|WIFI|PRES|GNSS);([^;\r\n]+);[^\r\n]*',blob,re.M)
    return b'\n'.join(line[0] for line in lines if float(line[1]) <= end)


def audit(bank):
    checks = []
    with sv.data() as archive:
        for pair in ((1,3),(1,4)):
            raw = archive.read(sv.member(pair))
            launch = sv.port.release.parse(sv.port.LAUNCH.search(raw).group())['POSI'][0]
            t, views = predict(bank,cut(raw,launch[0]+129.),launch)
            short, early = predict(bank,cut(raw,launch[0]+70.5),launch)
            n = len(short)
            if n < 139 or len(t) < 255 or len(early)!=10:
                raise ValueError('Insufficient audit')
            np.testing.assert_array_equal(short,t[:n])
            for k,a in views.items():
                np.testing.assert_allclose(a[:n],early[k],rtol=0,atol=1.e-7,equal_nan=True)
            checks.append(dict(ticks=n,methods=len(early)))
    return checks
