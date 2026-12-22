"""Diagnostic only. Compare motion vectors, using a known start per span."""
import numpy as np
from field16 import assessment
from tracking.train import xy
from . import inputs, surface, motion, HERE, stamps
from .inputs import sv


def integrate(i):
    a = inputs.load(i)
    h = motion.Motion(surface.surface(a).angle, motion.coefficients(i))
    moves = np.array([h.tick(*tick) for tick in zip(a['heading'], a['velocity'],
                     a['turn'], a['rise'], strict=True)])
    return {'old':a['velocity'], 'axis':moves[:,0], 'fit':moves[:,1],
            'blended':moves.mean(1)}


def diagnostics(vectors, t, origin, y, n):
    k = t.searchsorted(y[:,0], side='right')
    e,h = xy(y,origin).T
    point = e+1j*h
    d = point[n:]-point[:-n]
    seconds = y[n:,0]-y[:-n,0]
    transitions = np.cumsum(np.r_[0, np.diff(y[:,3]) != 0.])
    valid = ((transitions[n:] == transitions[:-n]) & (abs(d)>5.) & (seconds>4.))
    records = {'seconds':seconds[valid]}
    for name, v in vectors.items():
        predicted = np.r_[0., np.cumsum(v)][k]
        dz = (predicted[n:]-predicted[:-n])[valid]
        records[name] = abs(dz-d[valid])
    return records


def main():
    tracks = {i:integrate(i) for i in sv.ALL}
    labels = assessment.labels('development')
    spans = {}
    for n in (1,3,6):
        records = [diagnostics(tracks[i],*labels[i][2:],n) for i in sv.ALL]
        row = {}
        for k in records[0]:
            x = np.concatenate([r[k] for r in records])
            if k == 'seconds':
                row['count'] = len(x)
                row['median_seconds'] = round(float(np.median(x)),2)
            else:
                row[k] = dict(pass3=int((x<=3.).sum()),pass5=int((x<=5.).sum()),
                              median_m=round(float(np.median(x)),3),
                              p90_m=round(float(np.percentile(x,90)),3))
        spans[str(n)] = row
        print(n, row, flush=True)
    sv.train.dump(HERE/'displacement.json',dict(source=stamps('displacement.py motion.py '
                  'surface.py stride.json inputs.py'),spans=spans))


if __name__ == '__main__':
    main()
