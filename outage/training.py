"""Fit separate rotations for the three paired-route folds and a survey-only fit."""
import numpy as np
from uah_trial import calibration, development as dev
from . import course, rotations
from .cache import sv, HERE


def version():
    return {s:sv.train.digest(HERE/s) for s in ['training.py','course.py','rotations.py','gyro.py',
                        '../uah_trial/calibration.py','../uah_trial/development.json']}


def describe(errors):
    target, base, net = np.concatenate(errors,axis=1)
    def one(d):
        length = abs(abs(d)-abs(target))
        theta = abs(np.angle(d/target,deg=True))
        error = abs(d-target)
        return dict(n=len(target),mae_m=round(float(error.mean()),4),
                    length_mae_m=round(float(length.mean()),4),over5=int((error>5.).sum()),
                    heading_median=round(float(np.median(theta)),4),
                    heading_p90=round(float(np.percentile(theta,90)),4))
    return dict(before=one(base),after=one(net))


def fit():
    meta = dev.ready()
    labels, origin, steps = {}, {}, {}
    for pair in sv.ALL:
        a = dev.load(pair,meta)
        t, marks = a['t'],a['reference']
        raw = calibration.load(pair)
        delta = rotations.load(pair,t)
        features, _ = course.inputs(raw,delta)
        labels[pair] = course.targets(t,features,marks)
        origin[pair] = calibration.examples(t,raw['v'],marks)
        steps[pair] = (raw,delta,t,marks)
    folds = {}
    checked = []
    for omit in (*sv.ROUTES,None):
        keep,test = sv.split(omit)
        if any(p[0]==q[0] for p in keep for q in test) or set(keep)|set(test)!=set(sv.ALL):
            raise ValueError('Overlapping training route')
        coef = course.fit([labels[p] for p in keep])
        scale, rotation = calibration.solve([origin[p] for p in keep])
        folds[str(omit)] = dict(n=sum(len(labels[p][1]) for p in keep),
                            train=sorted({p[0] for p in keep}),scale=scale,rotation=rotation,
                            coeff=np.column_stack((coef.real,coef.imag)).tolist())
        for p in test:
            raw,delta,t,y = steps[p]
            base = calibration.apply(raw,(scale,rotation))['v']
            new = course.predict(raw,delta,coef)['v']
            cut = len(t)//2
            prefix = course.predict({k:v[:cut] for k,v in raw.items()},delta[:cut],coef)
            np.testing.assert_allclose(prefix['v'],new[:cut],rtol=0,atol=1e-10)
            px = sv.site17.xy(y,y[0,1:3])
            dy = np.diff(px[:,0]+1j*px[:,1])
            ix = t.searchsorted(y[:,0],side='right')
            mask = (abs(dy)>=5.)&(np.diff(y[:,3])==0)&(np.diff(y[:,0])<=45.)&(np.diff(y[:,0])>0.)
            def differ(v):
                return np.diff(np.r_[0j,v.cumsum()][ix])[mask]
            checked.append(np.stack([dy[mask],differ(base),differ(new)]))
    return dict(source=version(),folds=folds,dev_chords=describe(checked))


def parameters(omit):
    doc = sv.train.jsonfile(HERE/'fit.json')
    info = doc['folds'][str(omit)]
    if version()!=doc['source'] or info['train']!=[r for r in sv.ROUTES if r!=omit]:
        raise ValueError('Rebuild course weights')
    x,y = np.array(info['coeff']).T
    return x+1j*y,info['scale']*np.exp(1j*info['rotation'])


if __name__=='__main__':
    result = fit()
    print(result['dev_chords'])
    sv.train.dump(HERE/'fit.json',result)
