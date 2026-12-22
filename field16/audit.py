"""Audit survey interpolation independently of any live tracking metrics."""
import numpy as np
from . import survey
from .prepare import load,dev,sv,HERE


def score():
    count = 0
    paired,weights = [],[]
    meta = dev.ready()
    for pair in sv.ALL:
        view = load(pair)
        y = dev.load(pair,meta)['reference']
        args = view['t'],y,view['origin'],view['relative']
        weights.append(survey.align(*args)[2])
        n,errors = survey.withheld(*args)
        count += n
        paired.append(errors)
    errors = np.concatenate(paired)
    q = np.concatenate(weights)
    summary = dict(eligible=count,covered=len(errors),total_ticks=len(q),valid_ticks=int((q>0).sum()))
    for key,col in zip(['linear','aligned'],errors.T,strict=True):
        summary[key] = dict(mae=round(float(col.mean()),4),median=round(float(np.median(col)),4),
                            p90=round(float(np.percentile(col,90)),4),within3=int((col<=3).sum()),
                            within5=int((col<=5).sum()))
    return dict(source={s:sv.train.digest(HERE/s) for s in ('audit.py','survey.py','prepare.py')},
                **summary)


if __name__=='__main__':
    info = score()
    print(info)
    sv.train.dump(HERE/'survey.json',info)
