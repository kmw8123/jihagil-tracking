"""Diagnostic geometry only. Map positions and transforms never leave local memory."""
import json
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree


def require(condition, message):
    if not condition:
        raise ValueError(message)


def floor_guess(code):
    # A suffix is a hypothesis. It does not establish a true floor or area.
    require(re.fullmatch('[A-Z][BF][0-9]{2}', code) and int(code[2:]) > 0,
            'Unexpected layer code')
    return int(code[2:]) * (-1 if code[1] == 'B' else 1)


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def shapes(app, site):
    if site == 'ddp':
        data = read(app/'src/data/ddpFloors.json')
        def shape(k, field):
            return [[np.asarray(r, float) for r in p] for p in data[k][field]]
    else:
        require(site == 'gangnam', 'Unsupported station')
        data = read(app/'public/models/gangnam-isometric-catalog.json')['floors']
        def shape(k, field):
            tag = 'walkable' if field == 'original' else 'floor'
            pos = np.asarray(data[k][tag+'Positions'], float).reshape(-1,3)[:, [0,2]]
            faces = np.asarray(data[k][tag+'Indices'], int).reshape(-1,3)
            return [[q] for q in pos[faces]]
    return {(0 if k == 'G' else -int(k[1:])): (shape(k,'original'), shape(k,'outline'))
            for k in data}


class Raster:
    """Repeat the prior 1/8 metre horizontal raster, including its boundary convention."""
    def __init__(self, polygons):
        points = np.vstack([p[0] for p in polygons])
        self.offset = points.min(0)-2.
        size = np.ceil(8*(points.max(0)+2.-self.offset)).astype(int)
        require((size > 0).all() and int(size[0])*int(size[1]) < 100_000_000, 'Raster size')
        image = np.zeros(size[::-1], np.uint8)
        for polygon in polygons:
            rings = [np.rint(8*(r-self.offset)).astype(np.int32) for r in polygon]
            if len(rings)==1 and len(rings[0])==3:
                cv2.fillConvexPoly(image, rings[0], 1)
            else:
                cv2.fillPoly(image, rings, 1)
        boundary = image-cv2.erode(image, np.ones((3,3), np.uint8))
        self.tree = cKDTree(np.argwhere(boundary)[:, ::-1]/8+self.offset)
        self.image = image

    def query(self, x):
        require(x.ndim==2 and x.shape[1]==2 and np.isfinite(x).all(), 'Bad coordinates')
        pixel = np.rint(8*(x-self.offset)).astype(int)
        a = ((pixel>=0) & (pixel<self.image.shape[::-1])).all(1)
        inside = np.zeros(len(x),bool)
        inside[a] = self.image[pixel[a,1],pixel[a,0]] != 0
        distance = np.zeros(len(x))
        distance[~inside] = self.tree.query(x[~inside])[0]
        return distance


def interior(polygons, x):
    """Independent vector check at original polygon resolution. Boundary counts as inside."""
    inside = np.zeros(len(x), bool)
    for polygon in polygons:
        outer, *holes = [r.astype('f4') for r in polygon]
        if cv2.contourArea(outer) == 0:
            continue
        take = ~inside & (x>=outer.min(0)).all(1) & (x<=outer.max(0)).all(1)
        for i in np.flatnonzero(take):
            q = tuple(map(float,x[i]))
            inside[i] = (cv2.pointPolygonTest(outer,q,False) >= 0 and
                         all(cv2.pointPolygonTest(h,q,False) <= 0 for h in holes))
    return inside


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c,-s],[s,c]])


def platform_cases(app, polygons, src, code):
    # The line orientation and midpoint are fitted on AB02 only. No signal or AB01 values.
    fit = src[code=='AB02']
    require(len(fit)>1, 'Missing calibration layer')
    axis = np.linalg.svd(fit-fit.mean(0),full_matrices=False)[2][0]
    if axis[0] < 0:
        axis = -axis
    u = np.arctan2(axis[1],axis[0])
    f = fit @ rotation(u)
    center = .5*(f.min(0)+f.max(0)) @ rotation(u).T
    d = read(app/'research/station-expansion/ddp/graph-registration.json')
    angle = -d['2']['relocation']['rotation'][1]
    rot = rotation(angle)
    along = [p[0] @ rot for p in polygons]
    spans = [q[:,0] for q in along if np.ptp(q[:,0])>150 and np.ptp(q[:,1])<20]
    p = np.asarray([[n['x'],n['z']] for n in read(app/'src/data/ddp.json')['nodes']
                    if n['floor']=='B2' and n['kind']=='platform'])
    require(len(spans)==1 and len(p)==2, 'Platform geometry changed')
    target = np.array([.5*(spans[0].min()+spans[0].max()), (p @ rot)[:,1].mean()]) @ rot.T
    mask = np.isin(code, ['AB01','AB02'])
    def place(a):
        out = src.copy()
        out[mask] = (src[mask]-center) @ rotation(a).T + target
        return out
    turn = angle-u
    return (dict(shift_only=place(0.), candidate=place(turn), reverse=place(turn+np.pi)),
            dict(rotation_deg=round(float(np.degrees(turn)),4),
                 midpoint_change_m=round(float(np.linalg.norm(target-center)),3)))


def assess(model, mesh, x, floors):
    """Horizontal distance to each candidate layer. Unknown target layers remain missing."""
    g = model.geo
    ll = model.projection.wgs84(x)
    en = (ll-g['origin'])[:, ::-1]*[111320*np.cos(np.deg2rad(g['origin'][0])),111320]
    require(set(mesh)==set(g['levels']), 'Layers do not agree')
    result = {k: np.full(len(x),np.inf) for k in ('floor','path','other','outline')}
    result['vector'] = np.zeros(len(x), bool)
    for level, height in zip(g['levels'],g['heights'],strict=True):
        same = floors==level
        primary, alt = mesh[level]
        dist = Raster(primary).query(x)
        result['other'][~same] = np.minimum(result['other'][~same],dist[~same])
        if not same.any():
            continue
        xyz = g['xyz']
        path = xyz[np.abs(xyz[:,2]-height)<.65,:2]
        require(len(path)>0,'Missing level path')
        result['path'][same] = cKDTree(path).query(en[same])[0]
        result['floor'][same] = dist[same]
        result['outline'][same] = Raster(alt).query(x[same])
        result['vector'][same] = interior(primary, x[same])
    return result
