"""Assess correction cost, reversals and late screen readings for each acquisition strategy."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from collections import Counter
from .validate import (jobs,cache,output,load,MODES,corrected,mix,source,clock,score,returns,
                       HERE,ROOT,verify,checksum,summary,original)
from .recovery import screens


def audit(d,z,paths,y):
    i,truth=clock(d,y)
    old=paths['prior']
    valid=old[i,2]==y[1:,3]
    slow=abs(d['active'][1:])<.2
    prev=old[:,0]+1j*old[:,1]
    hit=abs(prev[i]-truth)<=5.
    good=abs(z[i]-truth)<=5.
    gap=abs(z[i]-prev[i])>5.
    result=Counter()
    for key,mask in (('screen',hit),('delayed',~hit&good),('miss',~hit&~good)):
        result[key]=int((valid&mask).sum())
        result[key+'_wide']=int((valid&mask&gap).sum())
    for name,path in paths.items():
        pos=path[:,0]+1j*path[:,1]
        step=abs(np.diff(pos))
        late=valid&~hit&good
        fixed=(abs(pos[i]-truth)<=5.)&(path[i,2]==y[1:,3])
        delta=pos-prev
        # Post-hoc: new deviations above 2m which fall below 0.5m within five seconds.
        away=abs(delta)>2.
        j=np.flatnonzero(away&~np.r_[False,away[:-1]])
        back=int((abs(delta[np.minimum(j[:,None]+np.arange(1,11),len(delta)-1)])<.5).any(1).sum())
        result.update({name+'_'+k:int(u) for k,u in dict(large=(step>1.50001).sum(),
            over_two=(step>2.00001).sum(),away=len(j),back=back,
            slow_over=(slow&(step>1.)).sum(),fixed=(late&fixed).sum(),lost=(valid&hit&~fixed).sum(),
            improved=(valid&~hit&~good&fixed).sum(),ticks=len(pos)).items()})
    return result


def one(job):
    inputs={}
    for mode in MODES:
        d=load(cache(job,mode))
        q=load(output(job,mode))
        z=mix(d,q)['ramp']
        paths=screens(d,q,z)
        if mode=='full':paths={k:corrected(job,d,v) for k,v in paths.items()}
        np.testing.assert_allclose(paths['prior'],original(job,mode),rtol=0.,atol=1.e-6)
        inputs[mode]=d,z,paths
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    return {m:(score(job,d,v),audit(d,z,v,y),{k:Counter(returns(p[:,2])) for k,p in v.items()})
            for m,(d,z,v) in inputs.items()}


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/recovery.py','passage_match/RECOVERY.md',
        'passage_match/recover_eval.py','motion_display/screen.py','passage_match/validate.py',
        'route_lattice/joint.json','route_lattice/joint.py','gap_control/adaptive.py')}


if __name__=='__main__':
    verify(HERE/'recovery_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,jobs()))
    verify(HERE/'recovery.json',summary(rows))
