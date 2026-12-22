"""Compare the bounded GPS front end and walking model with the long causal replay."""
from time import perf_counter_ns
import numpy as np
from signal_match.baseline import inputs,vector,variants
from fix_trust.train import HERE as TRUST
from fix_trust.model import predict
from fix_trust.validate import dest
from fix_trust.stream import Trust
from motion_bank.model import atlas
from motion_bank.validate import mode
from .validate import HERE,ROOT,YEARS,asset,observations,load,local,display,predfile,verify,checksum
from .stream import Walker
from .smooth import recent,powered


def run(yr):
    job=yr,'validation',0
    g,_,o,d,s,a=inputs(job)
    w=load(TRUST/'trust.npz')
    v=vector(variants(o,d,a)[0]['direct'])
    index=atlas(g)
    gps,i,err=predict(d['t'],d['gps'],v,d['ref'],d['floor'],index,w)
    trust=Trust(t0=s[0],ref=d['ref'],index=index,weights=w)
    n=min(len(v),400)
    ticks=[]
    fixes=[]
    for j in range(n):
        begin=perf_counter_ns()
        fixes.append(trust.step(d['t'][j],d['gps'][j],v[j],d['floor'][j]))
        ticks.append((perf_counter_ns()-begin)*1.e-6)
    np.testing.assert_allclose(fixes,gps[:n],atol=1.e-6,rtol=0.)
    # Replay the existing causal IMU/map predictions to isolate the signal stage.
    state=load(dest(job))
    obs=observations(job,state['t'])
    data=load(predfile(job))
    methods={}
    times=[]
    for case in ('combined','field','consensus'):
        alt=case=='consensus'
        key='combined' if alt else case
        motion=mode(state,key)
        x,ok=obs[key]
        p=powered((data[key]+data['static'])*.5) if alt else data[key]
        grid=asset(yr,key)
        z=local(motion,grid[1],p)
        targets=dict(cap=display(motion,z,False),walk=display(motion,z,True),
                     recent=display(motion,recent(motion,z),True))
        ref=Walker(t0=s[0],ref=d['ref'],model=grid,static=asset(yr,'static') if alt else None,
                   emphasize=alt)
        result=[]
        for j in range(n):
            begin=perf_counter_ns()
            result.append(ref.step(d['t'][j],motion['prior'][j],v[j],x[j],ok[j]))
            times.append((perf_counter_ns()-begin)*1.e-6)
        errors=[]
        for k,y in targets.items():
            z=np.stack([r[k] for r in result])
            np.testing.assert_allclose(z,y[:n],atol=1.e-5,rtol=0.)
            errors.append(float(np.nanmax(abs(z-y[:n]))))
        methods[case]=dict(ticks=n,max_abs=round(max(errors),8))
    return dict(ticks=n,eligible=int((i<n).sum()),accepted=int(np.isfinite(gps[:n,2]).sum()),
                variants=methods),ticks,times


def lock():
    return {k:checksum(ROOT/k) for k in ('fix_trust/stream.py','fix_trust/model.py',
        'walking_signal/stream.py','walking_signal/online_check.py','walking_signal/join_lock.json')}


if __name__=='__main__':
    rows={}
    a,b=[],[]
    for yr in YEARS:
        rows[yr],x,y=run(yr)
        print(yr,rows[yr],flush=True)
        a.extend(x);b.extend(y)
    print('front ms',np.percentile(a,[50,95,100]),'back ms',np.percentile(b,[50,95,100]))
    verify(HERE/'online_check.json',dict(sites=rows,hashes=lock()))
