"""Single candidate diversity test on frozen cold-building development walks."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from unseen_site import static_map as sm
from unseen_site.metrics import score,stats
from tracking.train import xy
from ..ipin import predict as p
from ..lifespan import trace
from ..radio import recover
from .model import locate

HERE=Path(__file__).parent
HOME=HERE.parent

def track(w,f,M,index,spread):
    file=p.src.CACHE/('sealed-'+M[0]+'-'+f.name)
    p.check(index[file.name]==p.sha(file),'Changed input')
    with np.load(file,allow_pickle=False) as z:raw=z['learned']
    d=sm.load_map(M[0],w['start'])
    obs=sm.observe(sm.observations(f,d[2]),w['t'])
    stairs=p.registered(M[1],d[1],False)
    def one(x,measurements,raw,mode,record):
        fixed,_=recover(x['t'],x['p'],x['start'],raw,measurements,stairs)
        frames=[{},{}] if record else [None,None]
        base,_=locate(x,fixed,d,measurements,{},alternative=mode,frames=frames[0])
        branch,e=locate(x,fixed,d,measurements,stairs,alternative=mode,frames=frames[1])
        return trace(base,branch,e,spread)['fade'],frames
    old,a=one(w,obs,raw,False,True)
    new,b=one(w,obs,raw,True,True)
    m=len(raw)//2
    head={k:(v if k=='start' or v.ndim==0 else v[:m+int(k=='p')]) for k,v in w.items()}
    prefix,_=one(head,obs[:m],raw[:m],True,False)
    np.testing.assert_array_equal(prefix,new[:m])
    np.testing.assert_array_equal(old[:,2],new[:,2])
    return (old,new),(a,b)

def evaluate(t,forecasts,frames,y):
    scores=[score(t,x,y) for x in forecasts]
    j=t.searchsorted(y[1:,0],side='right')-1
    g=xy(y[1:],y[0,1:3])
    available=[]
    for pools in frames:
        available.append(np.array([any(np.min(abs(pool[i]-complex(*q)))<=5. for pool in pools)
                         for i,q in zip(j,g,strict=True)]))
    return scores,available

def collect(rows):
    a,b=[np.vstack([r[0][i] for r in rows]) for i in range(2)]
    left,right=[np.concatenate([r[1][i] for r in rows]) for i in range(2)]
    ok=(a[:,0]<=5)&(a[:,1]==1)
    new=(b[:,0]<=5)&(b[:,1]==1)
    miss=(~ok)&(a[:,1]==1)
    return dict(control=stats([r[0][0] for r in rows]),current=stats([r[0][1] for r in rows]),
        gained=int(sum(new&~ok)),lost=int(sum(~new&ok)),old_support=int(sum(left)),new_support=int(sum(right)),
        gained_candidates=int(sum(right&~left)),lost_candidates=int(sum(~right&left)),
        previously_absent=int(sum(miss&~left)),restored_support=int(sum(miss&~left&right)),
        restored_screen=int(sum(miss&~left&new)),new_absent=int(sum((~new)&(b[:,1]==1)&~right)))

def main():
    frozen=p.read(HOME/'joint.json')
    p.check(all(p.sha(HOME/k)==v for k,v in frozen['source'].items()),'Changed sources')
    lock=p.read(p.HERE/'locked.json')
    m,maps=p.geometry()
    p.check(p.pins()==lock['source'] and maps==lock['public_maps'],'Input lock')
    prior=p.read(HOME/'calibration.json')['prior']
    spread=np.hypot(prior['angle_rad'],prior['speed_log'])
    index=p.read(p.src.HERE/'sealed.json')['hashes']
    groups=defaultdict(list)
    old,new=sha256(),sha256()
    for site,f in p.src.files(p.src.EVAL):
        w=p.src.view(site,f)
        results,frames=track(w,f,(site,m[site]),index,spread)
        old.update(results[0].tobytes())
        new.update(results[1].tobytes())
        # No ground truth before each complete sensor sequence is replayed.
        row=evaluate(w['t'],results,frames,p.src.label(f))
        del frames
        for k in [site,'all']:groups[k].append(row)
        print('row',len(groups['all']),flush=True)
    p.check(old.hexdigest()==frozen['prediction'],'Control trajectory')
    d={k:collect(rows) for k,rows in groups.items()}
    p.check(d['all']['control']==frozen['scores']['all']['joint'],'Control metrics')
    p.check(d['all']['old_support']==302 and d['all']['previously_absent']==204,'Support')
    doc=dict(development=True,field_verified=False,prefix=9,control=old.hexdigest(),
             prediction=new.hexdigest(),scores=d,
             source={k:p.sha(HERE/k) for k in ('PLAN.md','run.py','model.py','../joint.json','../support/audit.json')})
    p.src.save_json(HERE/'comparison.json',doc)
    print(d['all'])
if __name__=='__main__':main()
