"""Deterministic burst losses. Raw inputs never leave local storage."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from uah_trial import plan, tracker, landings, sensitivity, compare
from . import (cache, replay, evaluate, course, recovery, coast, training, rotations, guard)
from .cache import sv,HERE


def version():
    return {k:sv.train.digest(HERE/k) for k in ['interruption.py','guard.py','INTERRUPTION.md',
               'display_regression.json','display_development.json']}


def generate(job):
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        i,row = job
        omit = None if i in cache.REG else i[0]
        a,imu,events = cache.load(i)
        t = a['t']
        coef,base = training.parameters(omit)
        raw = dict(imu,v=imu['v']/base)
        new = course.predict(raw,rotations.load(i,t),coef)
        rise = landings.activity(a['pressure'],float(a['height']))
        velocity = (.7*new['v']+.3*imu['v'])*(1.-.58*rise)
        with sv.data() as z:
            diagram = plan.build(z,a['origin'])
            cores = landings.symbols(z,diagram,a['origin'],omit)
        sets = dict(full=events,sparse=sensitivity.limited(t,events,30.),none={})
        sets.update({str(k):guard.cycle(t,events,k) for k in (0,40,80)})
        out = {}
        for mode,obs in sets.items():
            if mode in replay.MODES:
                original,recover = row[mode+'_baseline'],row[mode+'_recover']
            else:
                original = tracker.estimate(a,diagram,imu,obs,cores=cores)
                recover = recovery.estimate(a,diagram,new,obs,cores=cores)
            joined = coast.render(original,recover,velocity,obs)
            cautious = guard.render(original,joined,obs)
            cut = len(t)//2
            np.testing.assert_array_equal(cautious[:cut],guard.render(original[:cut],joined[:cut],
                                          {k:v for k,v in obs.items() if k<cut}))
            if not obs:
                np.testing.assert_allclose(original,cautious,atol=1.e-9,rtol=0)
            out[mode] = (sensitivity.age(t,obs),original,joined,cautious)
        print('Interrupted reception',i,flush=True)
        return out


def evaluate_all(group):
    rows = replay.load(group)
    with ProcessPoolExecutor(max_workers=4) as pool:
        predictions = list(pool.map(generate,rows.items()))
    reference = list(evaluate.records(group))
    control = sv.train.jsonfile(HERE/('display_'+group+'.json'))
    result = {}
    for mode in predictions[0]:
        # Use the same paired scorer, with independent policy names on output.
        data = []
        for (r,h,row,y),p in zip(reference,predictions,strict=True):
            age,baseline,joined,guarded = p[mode]
            fields = dict(t=row['t'],origin=row['origin'],test_age=age,test_baseline=baseline,
                          test_learned=joined,test_recover=guarded)
            data.append((r,h,fields,y))
        scores = evaluate.summarize(data,'test')
        rename = dict(baseline='baseline',learned='coast',recover='guard')
        report = {k:{rename[m]:v for m,v in items.items()} for k,items in scores.items()}
        if mode in replay.MODES:
            for m in ('baseline','coast'):
                if report['scores'][m]!=control['modes'][mode]['scores'][m]:
                    raise ValueError('Display control changed')
        result[mode] = report
        print(group,mode,[(k,v['pass3'],v['pass5'],v['p90_m'],report['screens'][k]['reverse_1'])
                          for k,v in report['scores'].items()],flush=True)
    return result


if __name__=='__main__':
    src = version()
    results = {k:evaluate_all(k) for k in ('development','regression')}
    if src!=version():
        raise ValueError('Code changed during the run')
    sv.train.dump(HERE/'interruption.json',dict(source=src,**results))
