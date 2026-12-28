"""Post hoc particle support audit on a previously frozen dev replay."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import sys,inspect
import numpy as np
from ..ipin import predict as p
from ..lifespan import trace
from ..radio import recover
from tracking.train import xy
from unseen_site import static_map as sm

HERE=Path(__file__).parent
HOME=HERE.parent

def capture(fn,*args):
    src,start=inspect.getsourcelines(fn)
    at,=[start+i for i,x in enumerate(src) if x.strip()=='dif=center-last']
    frames={}
    def local(frame,event,arg):
        if event=='line' and frame.f_lineno==at:
            d=frame.f_locals
            frames[d['i']]=(d['pos'].copy(),d['wt'].copy(),d['center'],d['level'])
        return local
    def call(frame,event,arg):
        if event=='call' and frame.f_code is fn.__code__:return local
    p.check(sys.gettrace() is None,'Run separately from debugger')
    try:
        sys.settrace(call)
        result=fn(*args)
    finally:sys.settrace(None)
    return result,frames

def reason(target,pools,ends):
    if min(abs(x-target) for x in ends)<=5:return 'branch_hit'
    if min(abs(x[2]-target) for x in pools)<=5:return 'center_hit'
    hits=[abs(pos-target)<=5 for pos,_,_,_ in pools]
    if not any(m.any() for m in hits):return 'absent'
    mass=max(q[1][m].sum() for q,m in zip(pools,hits,strict=True))
    return 'under_one_pct' if mass<.01 else 'present'

def audit(site,f,index,meta,spread,log,sums):
    w=p.src.view(site,f)
    d=sm.load_map(site,w['start'])
    obs=sm.observe(sm.observations(f,d[2]),w['t'])
    stairs=p.registered(meta[site],d[1],False)
    cache=p.src.CACHE/('sealed-'+site+'-'+f.name)
    p.check(index[cache.name]==p.sha(cache),'Source changed')
    with np.load(cache,allow_pickle=False) as z:
        fixed,_=recover(w['t'],w['p'],w['start'],z['learned'],obs,stairs)
    base,a=capture(sm.locate,w,fixed,d,obs)
    (second,mark),b=capture(p.locate,w,fixed,d,obs,stairs)
    live=trace(base,second,mark,spread)['fade']
    log.update(live.tobytes())
    # Labels only after both trajectories and weights for this walk are frozen.
    y=p.src.label(f)
    goals=xy(y[1:],w['start'][1:3])
    idx=w['t'].searchsorted(y[1:,0],side='right')-1
    p.check(len(a)==len(b) and (idx>=0).all() and (y[1:,0]-w['t'][idx]<=.501).all(),'Missing input')
    for i,g,q,prev in zip(idx,goals,y[1:],y[:-1],strict=True):
        u,v=a[i],b[i]
        p.check(u[3]==v[3]==live[i,2] and len(u[0])==len(v[0])==768,'Different floors or count')
        target=complex(*g)
        ends=[complex(*z[i,:2]) for z in (base,second)]
        same=live[i,2]==q[3]
        hit=abs(complex(*live[i,:2])-target)<=5
        pools=[u,v]
        kind='ok' if same and hit else 'xy' if same else 'level' if hit else 'both'
        item=reason(target,pools,ends)
        change=prev[3]!=q[3]
        raw=any((abs(row[0]-target)<=5).any() for row in pools)
        bucket=[kind,site+'/'+kind,'total']
        if change:bucket+=['transition','transition/'+kind]
        for key in bucket:
            sums[key].update(dict(points=1,particle=int(raw),same=int(same),
                xy5=int(hit),hit5=int(same and hit),branches=int(any(abs(x-target)<=5 for x in ends))))
            sums[key][item]+=1

def main():
    frozen=p.read(HOME/'joint.json')
    p.check(all(p.sha(HOME/k)==v for k,v in frozen['source'].items()),'Joint files changed')
    meta,maps=p.geometry()
    lock=p.read(p.HERE/'locked.json')
    p.check(p.pins()==lock['source'] and maps==lock['public_maps'],'Map changed')
    prior=p.read(HOME/'calibration.json')['prior']
    spread=np.hypot(prior['angle_rad'],prior['speed_log'])
    signatures=p.read(p.src.HERE/'sealed.json')['hashes']
    sums=defaultdict(Counter); log=sha256()
    for site,f in p.src.files(p.src.EVAL):audit(site,f,signatures,meta,spread,log,sums)
    p.check(log.hexdigest()==frozen['prediction'],'Output changed')
    expected=frozen['scores']['all']['joint']
    for key,n in [('total','points'),('ok','hit5'),('xy','xy_only'),('level','floor_only'),
                  ('both','both'),('transition','transition')]:
        p.check(sums[key]['points']==expected[n],'Denominator changed')
    doc=dict(post_hoc=True,field_verified=False,prediction=log.hexdigest(),
        source={k:p.sha(HERE/k) for k in ('audit.py','PLAN.md','../joint.json')},
        counts={k:dict(v) for k,v in sums.items()})
    p.src.save_json(HERE/'audit.json',doc)
    print(sums['xy'],sums['transition'])
if __name__=='__main__':main()
