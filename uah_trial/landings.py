"""Surveyed vertical passages plus matched floor-plan symbols. No test locations."""
import cv2
import numpy as np
from tracking.train import xy
from . import plan, signals, survey as sv


def symbols(archive, diagram, origin, omit=None):
    # Use a documented middle-level drawing as a template reference. Only
    # repeated symbols in the drawing support extending the survey laterally.
    level = 1
    image = cv2.imdecode(np.frombuffer(archive.read(plan._DIR+'UAH_N1.jpg'),np.uint8),0)
    layer = diagram.layers[level]
    scale = abs(layer.factor)
    cx,cy = ((n-1)/2 for n in image.shape[::-1])
    points = []
    for pair in sv.split(omit)[0]:
        y = signals.load(pair)['mark']
        p = xy(y,origin)
        z = p[:,0]+1j*p[:,1]
        for j in np.flatnonzero(np.diff(y[:,3])):
            if abs(z[j]-z[j+1])<=3. and 5 <= y[j+1,0]-y[j,0] <= 90:
                points.append(.5*(z[j]+z[j+1]))
    if not points:
        return np.empty(0, complex)
    # Search at four rotations for a similar stair/elevator patch. The middle
    # drawing provides a soft horizontal prior, never proof of connectivity.
    patch = int(round(4.*scale))
    keep = []
    for anchor in points:
        loc = (anchor-layer.centre)*layer.factor
        u,v = int(round(cx+loc.real)),int(round(cy-loc.imag))
        if min(u,v,image.shape[1]-u,image.shape[0]-v) <= patch:
            continue
        tile = image[v-patch:v+patch+1,u-patch:u+patch+1]
        if tile.std()<18.:
            continue
        for k in range(4):
            shifted = loc*1j**k
            u,v = int(round(cx+shifted.real)),int(round(cy-shifted.imag))
            radius = int(round(1.75*scale))
            size = patch+radius
            win = image[v-size:v+size+1,u-size:u+size+1]
            if win.shape != (size*2+1,size*2+1):
                continue
            corr = cv2.matchTemplate(win,np.rot90(tile,k),cv2.TM_CCOEFF_NORMED)
            if corr.max()<.56:
                continue
            y,x = np.unravel_index(corr.argmax(),corr.shape)
            z = layer.centre+complex(u+x-radius-cx,cy-v-y+radius)/layer.factor
            if all(abs(z-other)>2.5 for other in keep):
                keep.append(z)
    return np.asarray(keep,complex)


def activity(pressure, height):
    # Convert the signed change over a trailing four-second interval to a
    # soft likelihood of diminished horizontal travel. No future plateau.
    end = np.arange(1,len(pressure))
    before = np.maximum(0,end-8)
    d = np.zeros(len(end))
    a,b = pressure[before],pressure[end]
    good = np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
    d[good] = abs(8434.5*np.log(a[good]/b[good]))/height
    return np.clip((d-.065)/.16,0.,1.)
