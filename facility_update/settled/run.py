"""One process. Pin prior code, predict, lock all displays, then run the scorer."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import os

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'

import numpy as np
from threadpoolctl import threadpool_limits
from ..ipin import predict as p
from ..radio import recover
from ..lifespan import trace
from unseen_site import static_map as sm
from . import filter,gate,screen

HOME=Path(__file__).resolve().parent
OLD=HOME.parent
ARMS=('joint','radio','delayed','settled')
check=p.check


def sources():
    return {name:p.sha(HOME/name) for name in
            ('PLAN.md','gate.py','filter.py','screen.py','run.py','grade.py',
             '../joint.json','../ipin/pixels.json','../ipin/locked.json')}


def preflight():
    joint=p.read(OLD/'joint.json')
    for name in ('joint.json','radio.json','lifespan.json'):
        check(all(p.sha(OLD/k)==v for k,v in p.read(OLD/name)['source'].items()),
              'Prior code changed')
    locked=p.read(p.HERE/'locked.json')
    meta,maps=p.geometry()
    check(p.pins()==locked['source'] and maps==locked['public_maps'],'Map changed')
    noise=p.read(OLD/'calibration.json')['prior']
    spread=np.hypot(noise['angle_rad'],noise['speed_log'])
    return joint,meta,spread,p.read(p.src.HERE/'sealed.json')['hashes']


def one(w,raw,base,d,obs,anchors,spread):
    fixed,n=recover(w['t'],w['p'],w['start'],raw,obs,anchors)
    if not n:
        np.testing.assert_array_equal(fixed,raw)
    nominal=sm.locate(w,fixed,d,obs) if n else base
    branch,event=p.locate(w,fixed,d,obs,anchors)
    joint=trace(nominal,branch,event,spread)['fade']
    decisions,reasons,delays=gate.schedule(nominal,w['p'],anchors)
    if decisions:
        controlled,approved=filter.locate(w,fixed,d,obs,decisions)
        np.testing.assert_array_equal(np.flatnonzero(approved),list(decisions))
    else:
        controlled,approved=nominal,np.zeros(len(nominal),bool)
    scores={}
    screens={'joint':joint,'radio':nominal}
    for name in ARMS[2:]:
        a,counts=screen.display(nominal,controlled,approved,spread,d,guard=name=='settled')
        valid=np.isfinite(a).all(axis=1)
        np.testing.assert_array_equal(a[valid,2],nominal[valid,2])
        screens[name]=a
        scores[name]=counts
    return screens,event,approved,reasons,delays,scores


def replay():
    joint,meta,spread,index=preflight()
    source=sources()
    p.src.save_json(HOME/'design.json',source)
    hashes={k:sha256() for k in ('base',*ARMS,'events','approvals')}
    transitions=Counter()
    by_site={k:Counter() for k in p.src.EVAL}
    delays=[]
    checks={a:Counter() for a in ARMS}
    walls={a:Counter() for a in ARMS}
    runs=[]
    for site,f in p.src.files(p.src.EVAL):
        w=p.src.view(site,f)
        t=w['t']
        file=p.src.CACHE/('sealed-'+site+'-'+f.name)
        check(index[file.name]==p.sha(file),'Trajectory changed')
        with np.load(file,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['t'],t)
            raw=saved['learned']
            base=saved['learned_static']
        d=sm.load_map(site,w['start'])
        obs=sm.observe(sm.observations(f,d[2]),t)
        anchors=p.registered(meta[site],d[1],False)
        displays,events,approvals,reasons,delay,guard=one(w,raw,base,d,obs,anchors,spread)
        # No look-ahead in the gate, candidate filter, fading or screen audit.
        mid=len(t)//2
        early={k:(v if k=='start' or not v.ndim else v[:mid+int(k=='p')]) for k,v in w.items()}
        a,b,c,*_=one(early,raw[:mid],base[:mid],d,obs[:mid],anchors,spread)
        np.testing.assert_array_equal(b,events[:mid])
        np.testing.assert_array_equal(c,approvals[:mid])
        for arm in ARMS:
            np.testing.assert_array_equal(a[arm],displays[arm][:mid])
            walls[arm].update(screen.inspect(d,displays['radio'],displays[arm]))
            checks[arm].update(guard.get(arm,{}))
        for key,arr in (displays|dict(base=base,events=events,approvals=approvals)).items():
            hashes[key].update(arr.tobytes())
        transitions.update(reasons)
        by_site[site].update(reasons)
        delays.extend(delay)
        runs.append((site,f,t,displays,events,approvals,bool(np.isfinite(w['p']).any())))
        print('Prefix verified',site,len(runs),flush=True)
    hashes={k:h.hexdigest() for k,h in hashes.items()}
    check(len(runs)==9 and hashes['base']==joint['base'] and hashes['joint']==joint['prediction']
          and hashes['radio']==p.read(OLD/'radio.json')['prediction'],'Prior output drift')
    check(sources()==source,'Source changed')
    check(walls['settled']['changed_ink']==0 and walls['settled']['chord_ink']==0,
          'Added segment crosses ink')
    document=dict(source=source,hashes=hashes,walks=len(runs),prefix_verified=True,
                  prior_reproduced=True,gate=transitions,by_site=by_site,guard=checks,walls=walls,
                  median_delay_s=float(np.median(delays))*.5 if delays else None)
    p.src.save_json(HOME/'sealed.json',document)
    check(document==p.read(HOME/'sealed.json'),'Seal failed')
    return document,runs


def main():
    with threadpool_limits(1):
        seal,runs=replay()
        from .grade import evaluate
        result=evaluate(runs,seal)
        check(seal['source']==sources(),'Code changed while scoring')
        p.src.save_json(HOME/'summary.json',result)
        print(seal['gate'],seal['walls']['settled'])
        for name,x in result['scores'].items():
            print(name,x['all']['hit5'],x['all']['transition5'],x['all']['missing'])


if __name__=='__main__':
    main()
