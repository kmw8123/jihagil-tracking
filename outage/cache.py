"""Build private, non-pickle replay inputs, with no evaluation checkpoint labels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.motion import median_pressure
from tracking.filter import fixes
from uah_trial import (score, release, survey as sv, calibration, signals, convert, radio,
                       odometry, development as dev, anchors)

HERE = Path(__file__).resolve().parent
LOCAL = sv.LOCAL/'outage'
EVENT = ('z','floor','value','sim','age')
KEYS = ('t','start','origin','s','height','pressure','gps')
MOTION = ('v','quality','turn')
REG = tuple(release.ASSIGNMENT)


def name(i):
    if i in REG:
        return 'replay%d.npz'%i
    sv.member(i)
    return 'survey%d_%d.npz'%i


def sensor(z, i):
    return convert.query(release.sensor(z,i) if i in REG else z.read(sv.member(i)))


def prepare(job):
    i,t,start,origin,motion,height = job
    with threadpool_limits(limits=1), sv.data() as z:
        raw = sensor(z,i)
        x = sv.port.release.parse(raw)
        actual,old = sv.site17.motion(x,start,dict(origin=origin,levels=np.arange(4),height=height),None)
        np.testing.assert_array_equal(t,actual)
        a = dict(t=t,start=start,origin=origin,s=motion,height=height,
                 pressure=median_pressure(x['PRES'],np.r_[start[0],t]),gps=fixes(x,t,start[0],origin))
        imu = calibration.apply(odometry.motion(raw,t,old),calibration.fit())
        obs = radio.observe(radio.fit(origin),signals.capture(raw,t))
        p = LOCAL/name(i)
        np.savez(p,**a,**imu,tick=list(obs),
                 **dict(zip(EVENT,map(np.asarray,zip(*obs.values(),strict=True)),strict=True)))
        print('Prepared',i,len(t),len(obs),flush=True)
        return p.name,sv.train.digest(p)


def load(i):
    if i not in REG:
        a = dev.load(i,dev.ready())
        return ({k:a[k] for k in KEYS},
                calibration.apply(calibration.load(i),calibration.fit(i[0])),anchors.load(i))
    p = LOCAL/name(i)
    meta = sv.train.jsonfile(LOCAL/'cache.json')
    if meta['source']!=sv.train.digest(Path(__file__)) or meta['files'][p.name]!=sv.train.digest(p):
        raise ValueError('Rebuild private cache')
    with np.load(p,allow_pickle=False) as f:
        d = dict(f)
    obs = {int(k):tuple(d[n][j] for n in EVENT) for j,k in enumerate(d['tick'])}
    return {k:d[k] for k in KEYS},{k:d[k] for k in MOTION},obs


def main():
    sv.private(LOCAL)
    items,token,stamp = score.forecasts()
    report = sv.train.jsonfile(sv.HERE/'result.json')
    if report['seal']!=token or report['commitment']!=stamp:
        raise ValueError('Different trial')
    refs = []
    with sv.data() as z:
        for pair in sv.ALL:
            x = sv.port.release.parse(b'\n'.join(sv.port.SURVEY.findall(z.read(sv.member(pair)))))
            refs.append((x['POSI'],x['PRES']))
    height = sv.site17.geometry(refs)[0]['height']
    jobs = [(i,t,start,origin,v['motion'],height) for i,(t,start,origin,v) in items.items()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(prepare,jobs))
    sv.train.dump(LOCAL/'cache.json',dict(source=sv.train.digest(Path(__file__)),files=files,stamp=stamp))


if __name__=='__main__':
    main()
