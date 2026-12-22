"""Build private sensor caches without copying checkpoint labels into predictions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from uah_trial import sensitivity, landings, calibration
from outage import cache, course, training, rotations, replay, coast, handover
from outage.cache import sv, dev
from . import magnetic

HERE = Path(__file__).resolve().parent
LOCAL = sv.LOCAL/'field16'
ALL = sv.ALL+cache.REG


def version():
    return {k:sv.train.digest(HERE/k) for k in ('prepare.py','magnetic.py','../outage/transition.json',
                                '../outage/fit.json','../outage/replay.py','../outage/rotations.py',
                                '../outage/coast.py','../outage/handover.py','../outage/cache.py')}


def prepare(job):
    i,row = job
    with threadpool_limits(limits=1),sv.data() as z:
        t = row['t']
        raw = cache.sensor(z,i)
        field = magnetic.channels(raw,t)
        cut = len(t)//2
        prefix = b'\n'.join(s for s in raw.splitlines() if float(s.split(b';',2)[1])<=t[cut-1])
        np.testing.assert_allclose(magnetic.channels(prefix,t[:cut]),field[:cut],atol=1.e-8,rtol=0.)
        a,imu,events = cache.load(i)
        np.testing.assert_array_equal(t,a['t'])
        turn = rotations.load(i,t)
        coef,base = training.parameters(None if i in cache.REG else i[0])
        source = dict(imu,v=imu['v']/base)
        if i in sv.ALL:
            np.testing.assert_allclose(source['v'],calibration.load(i)['v'],atol=1.e-10,rtol=0.)
        new = course.predict(source,turn,coef)
        rise = landings.activity(a['pressure'],float(a['height']))
        velocity = (.7*new['v']+.3*imu['v'])*(1.-.58*rise)
        # The training-side atlas uses no fitted route coefficients, nor any
        # cross-path quantities such as the fitted survey height.
        relative = abs(source['v'])*np.exp(1j*(np.cumsum(turn)-.5*turn))
        extra = {}
        sets = dict(full=events,sparse=sensitivity.limited(t,events,30.),none={})
        for mode,obs in sets.items():
            baseline,recover = row[mode+'_baseline'],row[mode+'_recover']
            joined = coast.render(baseline,recover,velocity,obs)
            age = sensitivity.age(t,obs)
            extra[mode] = handover.render(baseline,joined,age)
            extra[mode+'_age'] = age
        p = LOCAL/cache.name(i)
        np.savez(p,t=t,origin=a['origin'],start=a['start'],field=field,turn=turn,relative=relative,
                 heading=source['v'],velocity=velocity,quality=source['quality'],rise=rise,**extra)
        print('Prepared',i,len(t),np.isfinite(field).all(1).sum(),flush=True)
        return p.name,sv.train.digest(p)


def load(i):
    p = LOCAL/cache.name(i)
    meta = sv.train.jsonfile(LOCAL/'inputs.json')
    if meta['version']!=version() or sv.train.digest(p)!=meta['files'][p.name]:
        raise ValueError('Rebuild private inputs')
    with np.load(p,allow_pickle=False) as f:
        return dict(f)


def main():
    sv.private(LOCAL)
    src = version()
    entries = replay.load('development') | replay.load('regression')
    with ProcessPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(prepare,entries.items()))
    if src!=version():
        raise ValueError('Input code changed')
    sv.train.dump(LOCAL/'inputs.json',dict(version=src,files=files))


if __name__=='__main__':
    main()
