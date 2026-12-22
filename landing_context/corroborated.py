"""Secondary replay using independent inertial and local signal agreement."""
import numpy as np
from .model import match,recent,adjust
from .validate import HERE,verify,lock,context,height,evaluate
from .guard import corroborate,concordant

POLICIES=('inertia','agreement','both','evidence','sustained')


def floor_evidence(job,d,screen,bank):
    """Use on an unmodified selective display. Returns one displayed level per tick."""
    aux=context(job,d,screen,bank)
    return screen[:,2].copy() if aux is None else corroborate(*aux,'evidence')


def predict(job,d,screen,bank):
    h=height(job,d['t'])
    level=screen[:,2]
    a,q=match(bank,screen,d['v'],h,recent(level),level)
    concord=concordant(a,q,screen,d['p'],d['pts'])
    limited=adjust(screen,a,q*(q>=.5),d['ref'].item())
    shifted=adjust(screen,a,concord,d['ref'].item())
    aux=context(job,d,screen,bank)
    paths=dict(prior=screen,limited=limited,signal=shifted)
    for k in POLICIES:
        updated=level if aux is None else corroborate(*aux,k)
        paths[k]=np.c_[screen[:,:2],updated]
        if k=='both':paths['joint']=np.c_[shifted[:,:2],updated]
    return paths


if __name__=='__main__':
    verify(HERE/'lock.json',lock())
    verify(HERE/'corroborated.json',evaluate(predict))
