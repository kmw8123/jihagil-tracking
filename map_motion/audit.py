"""Stream all six masks with no coordinates passed on suppressed radio frames."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import cv2
import numpy as np
from field16 import assessment
from . import live, inputs, surface, motion, compute, policy, diagnose, stamps, HERE, MODES
from .inputs import sv


def worker(i):
    cv2.setNumThreads(1)
    a = inputs.load(i)
    geo = surface.surface(a)
    stride, pref = motion.coefficients(i), np.array(policy.read('preference')['coefficients'])
    if policy.selected()['kind'] != 'blended':
        raise ValueError('Unexpected spatial model')
    runs = {}
    for mode in MODES:
        state = live.Tracker(geo,a['launch'].item(),stride,pref)
        base, clock = a[mode],a[mode+'_age']
        smooth = np.empty_like(base)
        pos = np.empty((len(base),3),complex)
        conf = np.empty((len(base),3))
        timing = np.empty(len(base))
        for j,age in enumerate(clock):
            obs = ((a['wifi'][j],a['support'][j]) if age == 0.
                   else (np.zeros(12,complex),np.zeros(12)))
            begin = perf_counter_ns()
            smooth[j],pos[j],conf[j] = state.tick(base[j],age,a['heading'][j],a['velocity'][j],
                  a['turn'][j],a['rise'][j],a['gps'][j],a['mag'][j],a['power'][j],obs)
            timing[j] = (perf_counter_ns()-begin)/1.e6
        _,(z,w) = compute.results('regression','blended',i,mode)
        np.testing.assert_allclose(pos,z,atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(conf,w,atol=1.e-8,rtol=0.)
        runs[mode] = (dict(prior=base,smooth=smooth),clock,dict(blended=(pos,conf)),timing)
        print(i,mode,len(smooth),flush=True)
    return runs


def movement(rows, key):
    # Distances only. Count neither a user turn nor a correction as a known error.
    delta,back,second = [],[],[]
    for views,_,_ in rows.values():
        view = views[key]
        z = view[:,0]+1j*view[:,1]
        v = np.diff(z)
        delta.extend(abs(v))
        back.extend(np.maximum(0.,abs(v[1:])+abs(v[:-1])-abs(v[1:]+v[:-1])))
        second.extend(abs(np.diff(v)))
    return dict(length_m=round(float(np.sum(delta)),3), max_m=round(float(max(delta)),6),
                excess_m=round(float(sum(back)),3),delta_p95_m=round(float(np.percentile(second,95)),4))


def main():
    src = stamps('live.py audit.py returning.json returning.py preference.json diagnose.py online.json')
    control = policy.read('returning')['modes']
    ids = compute.ids('regression')
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = dict(zip(ids,pool.map(worker,ids),strict=True))
    labels = assessment.labels('regression')
    previous = {i:diagnose.baseline(i) for i in ids}
    report = {}
    for mode in MODES:
        rows = {i:results[i][mode][:3] for i in ids}
        table = assessment.table([(labels[i],*rows[i][:2]) for i in ids])
        if any(any(table[k][name] != control[mode][k][name] for name in table[k]) for k in
               ('scores','screens','paired')):
            raise ValueError('Changed live scores')
        candidate = diagnose.count(labels,rows,previous,'smooth','blended')
        time = np.concatenate([results[i][mode][3] for i in ids])
        report[mode] = dict(scores=table['scores']['smooth'], screens=table['screens']['smooth'],
                candidates=candidate, movement={k:movement(rows,k) for k in ('prior','smooth')},
                timing=dict(ticks=len(time),median_ms=round(float(np.median(time)),4),
                p95_ms=round(float(np.percentile(time,95)),4),max_ms=round(float(time.max()),4)))
    sv.train.dump(HERE/'audit.json',dict(source=src,modes=report))


if __name__ == '__main__':
    main()
