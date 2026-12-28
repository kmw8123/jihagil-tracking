"""Compare printed stair motifs under the same pressure and motion inputs."""
import numpy as np
from ..ink.mask_check import detect,strong_links,carve
from ..branches import validate as v

def motifs():
    levels,scale=detect()
    centers,_=strong_links(levels,scale)
    def select(k,points):
        t={(a[0].real,a[0].imag):a for core in levels[k] for a in core}
        return {key:t[q] for key,q in points.items()}
    return {k:select(k,c) for k,c in centers.items()}

def layout(start,controls,shapes,chart=None):
    ref,uv,images=controls
    frame,_=v.leg._affine(v.xy(ref,start[1:3]),uv)
    _,warp=v.grid(frame,images[0].shape)
    inv=np.linalg.inv(frame[:2])
    layers={};centers={};masks={}
    for k,points in shapes.items():
        group={}
        for key,arm in points.items():
            col,row=arm[0].real,arm[0].imag
            group[key]=complex(*((np.array([col,row])-frame[2])@inv))
        centers[k]=group
        if chart is not None:
            orig=chart[0][k]
            modified,zone=carve(orig,warp,points.values())
            layers[k]=np.where(zone,modified,orig)
            masks[k]=zone
            v.p.check(np.all(layers[k][~zone]==orig[~zone]),'Unrelated ink changed')
    return centers,layers,masks

def paired(marks,source,target):
    groups={}
    if abs(target-source)!=1:return groups
    for key in sorted(marks.get(target,{}).keys()&marks.get(source,{}).keys()):
        a,b=marks[source][key],marks[target][key]
        if abs(a-b)>1.05:continue
        groups.setdefault(key.rsplit('_',1)[0],[]).append((a,b))
    return groups
