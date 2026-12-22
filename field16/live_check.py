"""Rebuild local model weights from surveys. Verify every issued UAH replay frame."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import numpy as np
from threadpoolctl import threadpool_limits
from . import online,portable,memory,model,predict,prepare,assessment
from .prepare import sv,cache,LOCAL,HERE

WEIGHTS = LOCAL/'field_model.npz'


def version():
    return {k:sv.train.digest(HERE/k) for k in ('online.py','portable.py','live_check.py','memory.json')}


def worker(job):
    i,bank = job
    with threadpool_limits(limits=1):
        trees = portable.Trees.read(WEIGHTS)
        stream = online.Stream(bank,trees)
        a = prepare.load(i)
        d = predict.load(i)
        t = a['t']
        rows = np.empty((len(t),3),float)
        durations = np.zeros(len(t),float)
        signal = (a[k] for k in ('field','relative','heading','quality','velocity','full','full_age'))
        for j,step in enumerate(zip(*signal,strict=True)):
            begin = perf_counter_ns()
            rows[j] = stream.tick(*step)
            durations[j] = (perf_counter_ns()-begin)/1.e6
        z,p = d['field_z'],d['field_p']
        peaks = memory.clusters(z,p,np.zeros_like(p))
        anchor = memory.consensus(*peaks,a['full'][:,2],a['velocity'])
        expected = memory.render(a['full'],a['full_age'],a['velocity'],*anchor)
        e = np.linalg.norm(rows[:,:2]-expected[:,:2],axis=1)
        np.testing.assert_array_equal(rows[:,2],expected[:,2])
        print(i,len(t),np.max(e),int((e>.001).sum()),flush=True)
        return rows,e,durations


def main():
    src = version()
    weights = sv.train.jsonfile(HERE/'fit.json')['folds']['None']
    with threadpool_limits(limits=1):
        origin = prepare.load(cache.REG[0])['origin']
        samples,bank = model.build(None,origin)
        net,fit = model.fit(samples,False)
        if fit!=weights['field'] or len(bank.z)!=weights['atlas']:
            raise ValueError('Different weight source')
        portable.Trees.encode(net).write(WEIGHTS)
        trees = portable.Trees.read(WEIGHTS)
        tested = 0
        for x,_ in model.examples(samples,False):
            for i in range(0,len(x),256):
                part = x[i:i+256]
                np.testing.assert_allclose(trees.predict(part),net.predict(part),atol=1.e-12,rtol=0)
                tested += len(part)
        print('Reproduced scores',tested,flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = dict(zip(cache.REG,pool.map(worker,[(i,bank) for i in cache.REG]),strict=True))
    rows = []
    for i,lab in assessment.labels('regression').items():
        a = prepare.load(i)
        rows.append((lab,dict(prior=a['full'],online=runs[i][0]),a['full_age']))
    report = assessment.checked('regression','full',rows)
    errors,durations = [np.concatenate([v[k] for v in runs.values()]) for k in (1,2)]
    observed = sv.train.jsonfile(HERE/'memory.json')['regression']['full']
    if src!=version():
        raise ValueError('Source changed')
    timings = dict(median_ms=round(float(np.median(durations)),3),
                   p95_ms=round(float(np.percentile(durations,95)),3),
                   max_ms=round(float(np.max(durations)),3))
    sv.train.dump(LOCAL/'timing.json',timings)
    print(timings,flush=True)
    info = dict(source=src,rows=tested,trees=len(trees.left),width=trees.width,
                local_weight_bytes=WEIGHTS.stat().st_size,weight_sha256=sv.train.digest(WEIGHTS),
                frames=len(errors),over_mm=int((errors>.001).sum()),max_m=float(errors.max()),
                score_match=report['scores']['online']==observed['scores']['field'],report=report)
    if info['over_mm'] or not info['score_match']:
        raise ValueError('Single-frame results differ')
    sv.train.dump(HERE/'online.json',info)


if __name__=='__main__':
    main()
