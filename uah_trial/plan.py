"""Soft spatial prior from IPIN 2016 UAH floor plans only (see SOURCE.md).

Ground level may include the courtyard and outdoor approaches. On upper
levels the same courtyard is empty space. Ink is weak evidence of a wall:
the drawings also contain stairs, railings and door swings. This score is
for ranking hypotheses, never for excluding a path or inferring a floor.
"""
from dataclasses import dataclass
from zipfile import ZipFile

import cv2
import numpy as np


_DIR = "2016_IPIN_Competition_Track03/02-Supplementary_Materials/Maps/"


def _cost(gray, scale, upper):
    ink = (gray < 130).astype(np.uint8)
    # Estimate the space occupied by the walker around a line, reducing
    # the weight for thin/sparse lines such as individual stair treads.
    clearance = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    width = 2 * round(0.30 / scale) + 1
    density = cv2.boxFilter(ink, cv2.CV_32F, (width, width))
    wall = np.exp(-0.5 * (clearance * (scale / 0.26)) ** 2)
    wall *= 0.25 + 0.45 * np.minimum(1, 3 * density)
    if upper:
        # Bridge drafting gaps below ~0.8 m only to find open space.
        # Retain actual linework for the wall score through narrow doors.
        diameter = 2 * round(0.40 / scale) + 1
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        solid = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, disk)
        count, labels = cv2.connectedComponents(1 - solid, connectivity=4)
        h, w = gray.shape
        empty = np.zeros(count, dtype=bool)
        for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
            empty[edge] = True
        empty[labels[h // 2, w // 2]] = True
        empty[0] = False  # ink
        void = empty[labels].astype(np.float32)
        void = cv2.GaussianBlur(void, (0, 0), 0.55 / scale)
        np.maximum(wall, void, out=wall)
    return np.rint(255 * np.clip(wall, 0, 1)).astype(np.uint8)


@dataclass(frozen=True)
class _Layer:
    centre: complex
    factor: complex
    raster: np.ndarray


@dataclass(frozen=True)
class Plan:
    layers: dict[int, _Layer]

    def penalty(self, z: np.ndarray, level: int) -> np.ndarray:
        """Score East+i*North metres from build's origin, preserving shape.

        0 = no obstacle evidence, 1 = strong obstacle evidence or invalid
        position. Beyond the ground-floor image the plan has no evidence.
        An unsupported floor raises KeyError.
        """
        layer = self.layers[level]
        z = np.asarray(z, dtype=np.complex128)
        finite = np.isfinite(z)
        p = (np.where(finite, z, layer.centre) - layer.centre) * layer.factor
        h, w = layer.raster.shape
        x = np.rint((w - 1) / 2 + p.real)
        y = np.rint((h - 1) / 2 - p.imag)
        inside = finite & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        result = np.ones(z.shape, dtype=np.float32)
        if level == 0:
            result[finite] = 0
        result[inside] = layer.raster[y[inside].astype(np.intp),
                                      x[inside].astype(np.intp)] / 255.0
        return result


def build(archive: ZipFile, origin: np.ndarray) -> Plan:
    """Read only the official calibration and four JPEGs. No route lookups."""
    origin = np.asarray(origin, dtype=np.float64)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite [latitude, longitude] origin")
    text = archive.read(_DIR + "calib_mapa_UAH.cal").decode("ascii")
    rows = [line.split() for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("%")]
    if len(rows) != 7 or any(len(row) != 4 for row in rows):
        raise ValueError("Expected seven calibration rows for four UAH floors")
    layers = {}
    for name, floor, building, *params in zip(*rows):
        level = int(floor)
        if (building != "20" or level not in range(4) or level in layers
                or name != f"UAH_N{level}.jpg"):
            raise ValueError("Unexpected UAH map or floor")
        lat, lon, angle, scale = map(float, params)
        if not np.isfinite([lat, lon, angle, scale]).all() or not 0.01 <= scale <= 1:
            raise ValueError("Invalid map calibration")
        # Same local tangent approximation as tracking.train.xy.
        centre = 111320 * ((lon - origin[1]) * np.cos(np.deg2rad(origin[0]))
                           + 1j * (lat - origin[0]))
        # UAH: apply signed .cal rotation to world axes, then flip image y.
        # Verified on training POSI only. Negating the rotation put upper
        # level checkpoints over the central opening and outside the walls.
        factor = np.exp(1j * np.deg2rad(angle)) / scale
        buf = np.frombuffer(archive.read(_DIR + name), dtype=np.uint8)
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Invalid UAH map bitmap")
        layers[level] = _Layer(centre, factor, _cost(gray, scale, level > 0))
    return Plan(layers)
