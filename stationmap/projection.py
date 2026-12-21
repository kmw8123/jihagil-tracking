"""Vectorized equivalent of the app's source-derived EPSG:5186 placement.

All station placement values and comparison controls are read from the local
app checkout. Never run JavaScript from the supplied project.
"""
from dataclasses import dataclass
import re

import numpy as np


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_STATIONS = ("gangnam", "ddp", "wangsimni")


def _number(text, field):
    found = re.findall(r"\b"+field+r"\s*:\s*("+_NUM+r")\s*[,}]", text)
    if len(found) != 1 or not np.isfinite(float(found[0])):
        raise ValueError("Missing or invalid placement field: "+field)
    return float(found[0])


def _tm(lat, lon):
    # Same truncated GRS80 Transverse Mercator series as wgs84ToStationGrid.
    phi = np.deg2rad(lat)
    major = 6378137.
    f = 1 / 298.257222101
    e2 = f*(2-f)
    ep2 = e2/(1-e2)

    def arc(u):
        return major*((1-e2/4-3*e2**2/64-5*e2**3/256)*u
                      -(3*e2/8+3*e2**2/32+45*e2**3/1024)*np.sin(2*u)
                      +(15*e2**2/256+45*e2**3/1024)*np.sin(4*u)
                      -(35*e2**3/3072)*np.sin(6*u))

    n = major/np.sqrt(1-e2*np.sin(phi)**2)
    t = np.tan(phi)**2
    c = ep2*np.cos(phi)**2
    a = np.deg2rad(lon-127)*np.cos(phi)
    east = 200000+n*(a+(1-t+c)*a**3/6+(5-18*t+t*t+72*c-58*ep2)*a**5/120)
    north = 600000+arc(phi)-arc(np.deg2rad(38.))+n*np.tan(phi)*(
        a*a/2+(5-t+9*c+4*c*c)*a**4/24+(61-58*t+t*t+600*c-330*ep2)*a**6/720)
    return east, north


def _inverse(east, north):
    # Iterate a local inverse. Reject if the metre residual is > 1 micrometre.
    lat = 38+(north-600000)/111320
    lon = 127+(east-200000)/(111320*np.cos(np.deg2rad(lat)))
    for _ in range(8):
        x, y = _tm(lat, lon)
        dx, dy = east-x, north-y
        if np.all(np.hypot(dx, dy) <= 1e-6):
            return np.stack((lat, lon), axis=-1)
        lat = lat+dy/111320
        lon = lon+dx/(111320*np.cos(np.deg2rad(lat)))
    raise ValueError("Coordinate inversion failed")


@dataclass(frozen=True)
class Projection:
    station: str
    east: float
    north: float
    beta: float
    radius: float

    def _check(self, u, v):
        if not np.all(np.hypot(u, v) <= self.radius+1e-6):
            raise ValueError("Outside station projection radius")

    def _rotate(self, u, v):
        # Both station matrices are orthogonal reflections and self-inverse.
        c = np.cos(self.beta)*(-1 if self.station == "gangnam" else 1)
        s = np.sin(self.beta)
        return c*u+s*v, s*u-c*v

    def wgs84(self, xz):
        """Original map [x,z] in metres to WGS84 [latitude,longitude] degrees."""
        x, z = np.moveaxis(np.asarray(xz, dtype=float), -1, 0)
        self._check(x, z)
        e, n = self._rotate(x, z)
        return _inverse(self.east+e, self.north+n)

    def original_xz(self, latlon):
        """WGS84 [latitude,longitude] degrees to original map [x,z] in metres."""
        a = np.asarray(latlon, dtype=float)
        lat, lon = np.moveaxis(a, -1, 0)
        if not np.all(np.isfinite(a)) or np.any(abs(lat) >= 90) or np.any(abs(lon) > 180):
            raise ValueError("Invalid coordinates")
        e, n = _tm(lat, lon)
        self._check(e-self.east, n-self.north)
        return np.stack(self._rotate(e-self.east, n-self.north), axis=-1)


def controls(domain, station):
    """Independent proj4 fixtures maintained by the app. No static positions here."""
    js = (domain/"stationGeo.test.ts").read_text(encoding="utf-8")
    row = r"\[\s*['\"]"+re.escape(station)+r"['\"]"+(r"\s*,\s*("+_NUM+r")")*4+r"\s*\]"
    points = np.asarray(re.findall(row, js), dtype=float)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Missing independent projection controls for "+station)
    return points


def read_projection(root, station):
    if station not in _STATIONS:
        raise ValueError("No validated local projection for "+station)
    domain = root/"src/domain"
    sources = (domain/"georeference.ts").read_text(encoding="utf-8")
    gangnam = re.search(r"GANGNAM_GEOREFERENCE\s*=\s*(\{[^}]+\})", sources)
    if not gangnam or "EPSG:5186" not in gangnam[1]:
        raise ValueError("Expected the app EPSG:5186 placement")
    radius = _number(gangnam[1], "scopeRadius")
    if not 0 < radius <= 2000:
        raise ValueError("Unexpected station radius")
    if station == "gangnam":
        params = [_number(gangnam[1], k) for k in ("originE", "originN", "beta")]
    else:
        geo = (domain/"stationGeo.ts").read_text(encoding="utf-8")
        blocks = re.findall(r"\b"+station+r"\s*:\s*(\{[^}]+\})", geo)
        if len(blocks) != 1:
            raise ValueError("Missing or ambiguous station placement for "+station)
        params = [_number(blocks[0], k) for k in ("east", "north", "beta")]
    proj = Projection(station, *params, radius)
    p = controls(domain, station)
    error = np.linalg.norm(proj.original_xz(p[:, :2])-p[:, 2:], axis=1)
    if np.max(error) >= .008 or np.max(abs(proj.wgs84(p[:, 2:])-p[:, :2])) >= 1e-7:
        raise ValueError("Independent app placement control check failed for "+station)
    return proj
