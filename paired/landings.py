"""Transfer endpoints built exclusively from adjacent surveyed training markers."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
from tracking.source import LOCAL
from tracking.train import xy
from .cache import load_geo

@lru_cache(maxsize=4)
def connections(year):
    g=load_geo(year)
    links=defaultdict(list)
    for path in sorted((LOCAL/year/'train').glob('*.npz')):
        with np.load(path) as f:y=f['POSI']
        p=xy(y,g['origin']);z=p[:,0]+1j*p[:,1]
        for i in np.flatnonzero(np.diff(y[:,3])):
            dt=y[i+1,0]-y[i,0]
            if abs(z[i]-z[i+1])>18 or dt<3 or dt>65:continue
            l,r=y[i:i+2,3]
            links[(l,r)].append((z[i],z[i+1],dt))
    out={}
    for key,items in links.items():
        clusters=[]
        for x,y,t in sorted(items,key=lambda it:(it[0].real,it[0].imag,it[1].real,it[1].imag)):
            best=next((c for c in clusters if abs(c[0][0]-x)<2 and abs(c[0][1]-y)<2),None)
            if best is None:clusters.append([(x,y,t)])
            else:best.append((x,y,t))
        out[key]=[(sum(u for u,v,t in c)/len(c),sum(v for u,v,t in c)/len(c),float(np.median([t for u,v,t in c]))) for c in clusters]
    return out

def match(records,arrive,history,i,previous=0):
    # A course change does not supply a facility type. Estimate the closest
    # compatible observed entry/exit pair and allow ambiguity at parallel shafts.
    options=[]
    for src,dst,seconds in records:
        before=max(previous,i-int(np.clip(seconds,4,24)))
        if before>=i:before=max(0,i-1)
        entry=history[before]
        segment=dst-src
        progress=arrive-entry
        cost=.65*abs(entry-src)+.65*abs(arrive-(src+dst)*.5)+.30*abs(progress-.5*segment)
        options.append((cost,src,dst,seconds))
    options.sort(key=lambda e:e[0])
    best=options[0]
    margin=min((q[0]-best[0] for q in options[1:] if abs(q[2]-best[2])>5),default=100.)
    return best,margin

def correction(history,i,records,limit):
    if not records:return None
    (score,src,dst,sec),margin=match(records,history[i],history,i)
    if score>limit or margin<1.0:return None
    return src,dst,sec
