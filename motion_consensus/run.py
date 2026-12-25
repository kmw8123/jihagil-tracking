"""Seal full prefix-verified development trajectories before looking up measured checkpoints."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
from altitude_transfer.pressure import require
from recovery_map import replay,study
from recent_anchor import run as prev
from tracking.evaluate import evaluate
from tracking.filter import xy
from . import model

HERE=Path(__file__).resolve().parent


def sources():
    from twin_peak.run import sources as previous
    return previous()|replay.stamp('../motion_consensus/PLAN.md ../motion_consensus/model.py '
                    '../motion_consensus/run.py ../twin_peak/report.json ../twin_peak/freeze.json')


def digest(rows):
    h=sha256()
    for s,i,d,v,logs in rows:
        h.update(f'{s}-{i}'.encode())
        for a in (d['t'],d['origin'],*v.values(),*logs):
            require(not a.flags.writeable,'Unsealed output')
            h.update(np.array(a.shape,dtype='<i8').tobytes())
            x=a.view('<f8') if np.iscomplexobj(a) else a
            h.update(np.isfinite(x).tobytes())
            h.update(np.rint(np.nan_to_num(x)*1.e6).astype('<i8').tobytes())
    return h.hexdigest()


def prepare():
    before=sources()
    idx=prev.site.ready()
    groups={s:prev.site.training(s,idx) for s in prev.site.SITES}
    reg,stats=model.train(groups)
    print('Train',stats,flush=True)
    atlases={s:model.prev.gallery(r) for s,r in groups.items()}
    rows=[]
    motion=defaultdict(Counter)
    for (s,i,d,h),(a,j,m,f) in zip(replay.base.frozen(),replay.level_screens(),strict=True):
        require((s,i)==(a,j),'Order')
        np.testing.assert_array_equal(f['inertial'],h['previous'])
        w=prev.site.load(s,prev.site.codes(s,'validation')[i],idx)
        for k in ('t','origin'):
            np.testing.assert_array_equal(w[k],d[k])
            np.testing.assert_array_equal(d[k],m[k])
            d[k].setflags(write=False)
        b=np.c_[h['weak'][:,:2],f['hybrid'][:,2]]
        def predict(n):
            return model.predict(b[:n],model.prev.local.inputs(w,n),atlases[s],reg)
        v,log=predict(len(b))
        n=len(b)//2
        partial,tables=predict(n)
        for left,right in zip(tables,log,strict=True):
            np.testing.assert_allclose(left,right[:n],rtol=0,atol=1e-7,equal_nan=True)
            right.setflags(write=False)
        for key in model.ARMS:
            np.testing.assert_allclose(partial[key],v[key][:n],rtol=0,atol=1e-7,equal_nan=True)
            replay.old.validate_display(b,v[key])
        views=dict(weak_hybrid=b,**v)
        for key,value in views.items():
            value.setflags(write=False)
            motion[key].update(replay.old.activity(b,value))
        rows.append((s,i,d,views,log))
        print('Prefix',len(rows),flush=True)
    require(before==sources() and len(rows)==9,'Scope changed')
    meta=dict(train=stats,dev=len(rows),source=before,motion=dict(motion),signature=digest(rows))
    replay.old.save(HERE/'freeze.json',meta)
    return rows


def grade(rows):
    freeze=json.loads((HERE/'freeze.json').read_text('utf8'))
    require(freeze['signature']==digest(rows) and freeze['source']==sources(),'Different run')
    require([(s,i) for s,i,*_ in rows]==[(s,i) for s in prev.site.SITES
            for i in range(len(prev.site.codes(s,'validation')))],'Order changed')
    results=defaultdict(list)
    labels=[]
    routes={}
    counts=defaultdict(Counter)
    for s,i,d,views,(z,centers) in rows:
        y=study.truth(s,i)
        family=routes.setdefault((s,study.undirected(study.seq(y))),len(routes))
        labels.extend([(family,int(np.any(np.diff(y[:,3]))),int(d['gyro']))]*(len(y)-1))
        for key,v in views.items():
            results[key].append(evaluate(d['t'],v,y,d['origin']))
        ticks=d['t'].searchsorted(y[1:,0],side='right')-1
        require((ticks>=0).all(),'Clock')
        target=xy(y[1:],d['origin'])
        for k,(err,same,_) in enumerate(results['weak_hybrid'][-1]):
            if not same:continue
            m=counts['far' if err>10 else 'middle' if err>5 else 'close']
            here=complex(*target[k])
            t=ticks[k]
            hit=abs(z[t]-here)<=5.
            m.update(n=1,first_found=int(hit[:,0].any()),twin_found=int(hit.any()),
                     center=int(abs(centers[t,0]-here)<=5.),confirmed_center=int(abs(centers[t,1]-here)<=5.))
    data={k:np.vstack(v) for k,v in results.items()}
    b=data['weak_hybrid']
    order,m,g=np.array(labels).T
    masks=dict(all=order>=0,multi=m==1,single=m==0,first=b[:,2]==1,same=b[:,2]==0,gyro=g==1,without=g==0)
    def summary(t):return {k:study.compare(b[t],v[t]) for k,v in data.items()}
    out=dict(groups={k:summary(t) for k,t in masks.items()},routes=[summary(order==k) for k in range(len(routes))],
             search=dict(counts),signature=freeze['signature'])
    old=json.loads((prev.HERE/'floor.json').read_text('utf8'))
    diagnosis=json.loads((prev.HERE/'diagnosis.json').read_text('utf8'))['breakdown']
    matched=json.loads((HERE.parent/'twin_peak'/'report.json').read_text('utf8'))['search']
    for k,t in counts.items():
        require(t['twin_found']==matched[k]['twin_found'],'Other candidate changed')
        require(t['first_found']==diagnosis['good' if k=='close' else k]['at_least_one'],'First candidate changed')
    for k,r in out['groups'].items():require(old['groups'][k]['weak_hybrid']==r['weak_hybrid'],'Baseline drift')
    for r,a in zip(old['routes'],out['routes'],strict=True):require(r['weak_hybrid']==a['weak_hybrid'],'Route drift')
    replay.old.save(HERE/'report.json',out)
    print(out['search'])
    for k,v in out['groups']['all'].items():print(k,v,freeze['motion'][k])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        grade(prepare())
