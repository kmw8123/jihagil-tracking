"""Replay the full candidate and correction chain one sample at a time."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import numpy as np
from field16 import prepare
from map_motion import inputs, motion, surface, policy as old
from . import arc, build, evaluate, learn, online, policy, rank, sensors, HERE, stamps
from .sensors import sv


def worker(i):
    a=inputs.load(i)
    data=prepare.load(i)
    coef=np.array(old.read('preference')['coefficients'])
    prior,age,_=evaluate.prior(a,'regression',i,'none',coef)
    net=learn.load(i)
    bank=arc.index(sv.ALL,data['origin'])
    geo=surface.surface(a)
    stride=motion.coefficients(i)
    h=sensors.load(i)
    height=data['field'][:,0]
    steps=motion.Motion(geo.angle,stride)
    fields=(a['heading'],a['velocity'],a['turn'],a['rise'])
    step=np.array([.5*sum(steps.tick(*u)) for u in zip(*fields,strict=True)])
    batch=build.load(build.path(i),'regression')
    tracks=rank.banks(batch,net,a['floor'],step)
    expected=rank.render(prior,age,tracks)
    results={}
    for method in dict.fromkeys(('rotate',policy.selected())):
        if method=='prior':
            continue
        state=online.Tracker(bank,geo.angle,stride,net,method)
        times=[]
        actual=[]
        for row in zip(prior,age,*fields,height,h,strict=True):
            start=perf_counter_ns()
            actual.append(state.tick(*row))
            times.append((perf_counter_ns()-start)*1.e-6)
        out=np.array(actual)
        np.testing.assert_allclose(out,expected[method],rtol=0.,atol=1.e-7)
        results[method]=float(abs(out-expected[method]).max()),np.array(times)
    print('Audited',i,len(h),flush=True)
    return results


def main():
    src=stamps('online.py audit.py regression.json')
    if evaluate.source('regression')!=policy.read('regression')['source']:
        raise ValueError('Changed forecast')
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(worker,sensors.cache.REG))
    report={}
    for key in results[0]:
        t=np.concatenate([r[key][1] for r in results])
        report[key]=dict(ticks=len(t),max_abs=max(r[key][0] for r in results),
            median_ms=round(float(np.median(t)),4),p95_ms=round(float(np.percentile(t,95)),4),
            peak_ms=round(float(t.max()),4))
        print(key,report[key])
    if src!=stamps(' '.join(src)):
        raise ValueError('Changed during replay')
    sv.train.dump(HERE/'audit.json',dict(source=src,none=report))


if __name__=='__main__':
    main()
