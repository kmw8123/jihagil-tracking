"""Post-analysis only. No new fitted offsets and no threshold selection."""
import numpy as np
from map_filter.evaluate import stamp,save,require
from .reference import HERE,read_site,SCENES,distance


def check(p,base,delay):
    i,j=np.triu_indices(len(base),1)
    bound=np.linalg.norm(base[i]-base[j],axis=1)
    require(delay.shape==(len(p),len(bound)) and np.isfinite(delay).all(),'No usable timing')
    # If transmitters are coplanar, their measured range difference cannot exceed
    # their separation. Only planar coordinates and averaged relative samples are provided.
    excess=np.abs(delay)-bound
    outside=excess>1.e-7
    deviation=np.abs(delay-distance(p,base))
    return dict(locations=len(p),pairTests=int(delay.size),contradictoryPairs=int(outside.sum()),
        contradictorySites=int(outside.any(axis=1).sum()),overOneSample=int((excess>4.88).any(axis=1).sum()),
        medianAbsoluteMismatchCm=round(100*float(np.median(deviation))),
        observedWidthCm=sorted(round(float(x)*100) for x in np.ptp(p,axis=0)))


def run():
    lock=stamp(HERE/'radio.json')
    report={}
    for which in SCENES:
        p,base,_,delta,_=read_site(which)
        report[which]=check(p,base,delta)
    require(lock==stamp(HERE/'radio.json'),'Unstable report')
    print(report)
    save(HERE/'physics.json',dict(after=lock,source=stamp(HERE/'physics.py'),diagnostic=True,
          modelChanged=False,assumesPlanarGeometry=True,stats=report))


if __name__=='__main__':
    run()
