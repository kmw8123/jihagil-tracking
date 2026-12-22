"""Post-score sensitivity only. Keep original commitments unchanged."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.motion import median_pressure
from tracking.filter import fixes
from tracking.train import xy
from paired.score import evaluate,tables
from recorder_channels.evaluate import success
from . import (score, seal, release, tracker, survey as sv,
               signals, radio, convert, calibration, odometry, plan, landings)


def limited(t, events, seconds):
    # Suppress whole scan results. No choice based on their quality or future receipts.
    output = {}
    previous = -np.inf
    for k in sorted(events):
        if t[k]-previous>=seconds:
            output[k] = events[k]
            previous = t[k]
    return output


def age(t, events):
    ticks = np.arange(len(t))
    seen = np.zeros(len(t),bool)
    if len(events):
        seen[list(events)] = True
    last = np.maximum.accumulate(np.where(seen,ticks,-1))
    return np.where(last<0,np.inf,t-t[last])


def worker(job):
    i,t,start,origin,views,height = job
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        with sv.data() as archive:
            raw = release.sensor(archive,i)
            diagram = plan.build(archive,origin)
            cores = landings.symbols(archive,diagram,origin)
        sensor = convert.query(raw)
        x = sv.port.release.parse(sensor)
        actual,old = sv.site17.motion(x,start,dict(origin=origin,levels=np.arange(4),height=height),None)
        np.testing.assert_array_equal(t,actual)
        a = dict(t=t,start=start,origin=origin,s=views['motion'],height=height,
                 pressure=median_pressure(x['PRES'],np.r_[start[0],t]),
                 gps=fixes(x,t,start[0],origin))
        imu = calibration.apply(odometry.motion(sensor,t,old),calibration.fit())
        bank = radio.fit(origin)
        events = radio.observe(bank,signals.capture(sensor,t))
        slow = limited(t,events,30.)
        actions = {'full':events, 'sparse':slow, 'none':{}}
        results = {}
        for key,obs in actions.items():
            for muted in (False, True):
                query = dict(a,gps=np.full_like(a['gps'],np.nan)) if muted else a
                output = tracker.estimate(query,diagram,imu,obs,cores=cores)
                results[key+('_mute' if muted else '')] = output
        for name,key in [('full','fused'),('none','map')]:
            np.testing.assert_allclose(views[key],results[name],atol=1.e-7,rtol=0.,equal_nan=True)
        results['cosine'] = views['cosine']
        print('Reproduced original models and receiver masks',len(t),flush=True)
        return results, age(t,events), len(events),len(slow),bank.z,bank.floor


def compare(rows,mask):
    tab = {name:rows[name][mask] for name in rows}
    out = dict(n=int(mask.sum()))
    for k,d in tab.items():
        out[k] = int(success(d).sum())
    return out


def analyze(items, runs):
    labels = []
    data = {}
    totals = {k:dict(seconds=0.,events=0,limited=0) for k in (3,4)}
    with sv.data() as archive:
        for i,(results,recency,n,m,z,f) in zip(items,runs,strict=True):
            t,start,origin,views = items[i]
            _,gt = release.names(i)
            with archive.open(gt) as stream:
                y = np.array([release.parse(row,origin) for row in stream if row.strip()])
            _,phone,_ = release.ASSIGNMENT[i]
            totals[phone]['seconds'] += .5*len(t)
            totals[phone]['events'] += n
            totals[phone]['limited'] += m
            coords = xy(y[1:],origin)
            loc = coords[:,0]+1j*coords[:,1]
            survey_gap = np.min(np.where(f[None,:]==y[1:,3,None],
                                         abs(loc[:,None]-z[None,:]),np.inf),axis=1)
            k = t.searchsorted(y[1:,0],side='right')-1
            elapsed = np.where(k>=0,recency[k]+(y[1:,0]-t[k]),np.inf)
            labels.append(np.c_[elapsed,survey_gap,np.full(len(loc),phone),np.diff(y[:,3])!=0])
            for name,path in results.items():
                data.setdefault(name,[]).append(evaluate(t,path,y,origin))
    values = {k:np.vstack(v) for k,v in data.items()}
    t,g,p,h = np.vstack(labels).T
    masks = dict(recent_5=t<=5.,age_5_15=(t>5.)&(t<=15.),older_15=t>15.,
                 near_survey=g<=5.,far_survey=g>5.,changed=h==1,other=h==0)
    for phone in (3,4):
        masks['phone_'+str(phone)] = p==phone
        masks['recent_'+str(phone)] = (p==phone)&(t<=5.)
        masks['stale_'+str(phone)] = (p==phone)&(t>5.)
    scores = {k:tables(v) for k,v in values.items()}
    frozen = sv.train.jsonfile(sv.HERE/'result.json')['scores']
    for key,name in [('full','fused'),('none','map'),('cosine','cosine')]:
        if scores[key]!=frozen[name]:
            raise ValueError('Cannot reproduce trial')
    return dict(scores=scores,receivers=totals,
                groups={k:compare(values,mask) for k,mask in masks.items()})


def main():
    frozen,token = seal.check()
    items,original,stamp = score.forecasts()
    report = sv.train.jsonfile(sv.HERE/'result.json')
    if token!=original or report['commitment']!=stamp:
        raise ValueError('Changed forecast')
    # Use the original, unrounded survey height for pressure and motion.
    refs = []
    with sv.data() as archive:
        for pair in sv.ALL:
            blob = archive.read(sv.member(pair))
            x = sv.port.release.parse(b'\n'.join(sv.port.SURVEY.findall(blob)))
            refs.append((x['POSI'],x['PRES']))
    height = sv.site17.geometry(refs)[0]['height']
    jobs = [(i,*row,height) for i,row in items.items()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(worker,jobs))
    out = analyze(items,runs)
    for k,m in out['scores'].items():
        print(k,m['pass3'],m['pass5'],m['p90_m'])
    for k,v in out['groups'].items():
        print(k,v['n'],v['full'],v['cosine'])
    sv.train.dump(sv.HERE/'sensitivity.json',dict(seal=token,commitment=stamp,
                  source=sv.train.digest(sv.HERE/'sensitivity.py'),**out))


if __name__=='__main__':
    main()
