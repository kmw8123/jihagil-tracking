"""Continuous soft constraints from official plans. One metre per grid cell."""
from dataclasses import dataclass
import numpy as np
import cv2
from uah_trial import plan
from . import stamps
from .inputs import sv, LOCAL

HALF = 104
SIDE = 2*HALF+1
GRID = np.arange(-HALF, HALF+1, dtype=np.float32)


def source():
    return stamps('surface.py ../uah_trial/plan.py')


def project(data, scale):
    # Box integration before resampling avoids missing sub-metre features.
    width = int(round(scale/2))*2+1
    tmp = cv2.blur(np.float32(data), (width, width))
    h, w = data.shape
    x = (scale*GRID+(w-1)*.5).astype('f')
    y = (scale*GRID+(h-1)*.5).astype('f')
    return cv2.remap(tmp, *np.meshgrid(x, y), cv2.INTER_LINEAR)


def costs(img, raster, scale, level):
    dist = cv2.distanceTransform(np.uint8(img > 157), cv2.DIST_L2, 5)
    # Enclosed small rooms are less likely than open halls, but remain possible.
    _, label, area, _ = cv2.connectedComponentsWithStats(np.uint8(dist > .45*scale), connectivity=4)
    metres = area[:, cv2.CC_STAT_AREA]/scale**2
    metres[0] = 0.
    small = np.clip((60.-metres[label])/60., 0., 1.)
    line = project(np.maximum(raster/255., .5*(dist < .18*scale)), scale)
    clutter = project(small, scale)
    if level > 0:
        line[project(np.ones_like(img), scale) < .5] = 1.
    return np.float32(.98*line+.105*clutter)


def create():
    cv2.setNumThreads(1)
    sv.private(LOCAL)
    with sv.data() as archive:
        diagram = plan.build(archive, np.zeros(2))
        layer = diagram.layers[0]
        scale = abs(layer.factor)
        angle = layer.factor/scale
        planes = []
        for f in range(4):
            key = plan._DIR+'UAH_N%d.jpg'%f
            raw = np.frombuffer(archive.read(key), np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            q = diagram.layers[f]
            if q.factor != layer.factor or q.centre != layer.centre:
                raise ValueError('Unaligned plans')
            planes.append(costs(im, q.raster, scale, f))
    p = LOCAL/'cost.npz'
    np.savez(p, angle=angle, walls=planes)
    sv.train.dump(LOCAL/'cost.json', dict(source=source(), digest=sv.train.digest(p)))


@dataclass
class Surface:
    angle: complex
    walls: np.ndarray
    centre: complex
    cores: np.ndarray

    def pixel(self, point):
        return HALF*(1+1j)+((point-self.centre)*self.angle).conjugate()

    def metric(self, pixel):
        return self.centre+(pixel-HALF*(1+1j)).conjugate()/self.angle


def surface(a):
    p = LOCAL/'cost.npz'
    if sv.train.jsonfile(LOCAL/'cost.json') != dict(source=source(), digest=sv.train.digest(p)):
        raise ValueError('Changed plan')
    if np.ptp(a['centres'].real)+np.ptp(a['centres'].imag) != 0.:
        raise ValueError('Different floor origins')
    with np.load(p, allow_pickle=False) as f:
        return Surface(complex(f['angle'].item()), f['walls'], a['centres'][0], a['cores'])


if __name__ == '__main__':
    create()
