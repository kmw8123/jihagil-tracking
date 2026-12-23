"""Repeat the frozen development comparisons with a stateful controller."""
import sys,hashlib
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import radio as r, stamp,save,check,read,SITES
from .live import Fusion

PAIRS=(('recovery','adaptive'),('fusion','adaptive'))


def version(case):
    return r.version(case)|stamp('LIVE.md live.py live_check.py evaluate.py ../passability/__init__.py radio-'+case+'.json')


def inputs(case,w,job,keys,signature):
    raw=r.g.inputs(w,'research')
    n=len(raw['t'])//2
    short=r.g.c.infer.truncate(raw,n)
    if case=='timed':
        with np.load(r.g.p.aux.target(job),allow_pickle=False) as f:
            times=f['WIFI'][:,0].copy()
        signature.update(len(times).to_bytes(8,'little'))
        signature.update(times.astype('<f8').tobytes())
        short,_=r.timed.select(short,times[times<=short['t'][-1]])
        raw,_=r.timed.select(raw,times)
    mode='off' if case=='off' else 'full'
    early=r.s.r.select(short,keys,mode)
    full=r.s.r.select(raw,keys,mode)
    ref=r.g.c.infer.truncate(full,n)
    for k in early:
        np.testing.assert_array_equal(early[k],ref[k])
    return full


def replay(a,old,graph,grid,peak,q):
    expected=r.merge(a,graph,grid,peak,q,old)
    y,x=old.copy(),old.copy()
    same,adapt=Fusion(),Fusion(True)
    for j,(t,b,v,z,c,d,w) in enumerate(zip(a['t'],old,a['v'],graph,grid,peak,q,strict=True)):
        fix=(complex(*b[:2]),b[2],v,z,c,d,w) if np.isfinite(b).all() else None
        for controller,out in ((same,y),(adapt,x)):
            value=controller.tick(t,fix)
            if value is not None:
                out[j,:2]=value.real,value.imag
    np.testing.assert_allclose(y,expected,rtol=0,atol=1.e-7)
    return dict(prior=a['base'],fusion=y,adaptive=x,recovery=old)


def main(case):
    ref=read('radio-'+case)
    src=version(case)
    files=r.predict.inputs('phone')
    check(ref['source']==r.version(case),'Stale reception inputs')
    grade=r.e.Grade('phone')
    samples=Counter()
    signature=hashlib.sha256()
    for site in SITES:
        net=r.s.r.load(site)
        grid,keys=r.g.survey(r.g.p.train(site,files[0]),net,'research')
        atlas=r.s.Atlas(net)
        graph=r.predict.transition.Map(r.learn.load(site),net)
        for i,w,b in r.predict.data('phone',site,*files):
            a={k:b[k] for k in ('t','v','base')}
            obs=inputs(case,w,(site,'validation',i),keys,signature)
            p,fresh=r.predict.score_stream(obs,a,net,'research',keys)
            samples.update(ticks=len(p),walks=1,times=len(np.unique(obs['time'])),
                           ticks_with_reception=int(fresh.sum()),wifi=int((obs['kind']==0).sum()),
                           ble=int((obs['kind']==1).sum()))
            peak,power=atlas.decode(p,a['base'][:,2])
            z,q=peak[:,0],power[:,0]
            trail=r.s.field.replay(grid,p,a['base'],a['v'],fresh)
            previous=r.s.recover.apply(a|trail,z,q)
            tracks,_=r.predict.transition.replay(graph,p,a['base'],a['v'],fresh)
            out=replay(a,previous,r.quality.xy(tracks['raw_graph']),trail['z'],z,q)
            grade.add(site,i,b,out)
        print(case,site,grade.walks,flush=True)
    result=grade.result(PAIRS)
    check(samples==ref['samples'] and src==version(case) and files==r.predict.inputs('phone')
          and all(result['values'][k]==ref['values'][k] and result['stats'][k]==ref['stats'][k]
                  for k in ('recovery','prior','fusion')),'Changed positions')
    for k,row in result['values'].items():
        z=row['scores']
        print(case,k,z['pass3'],z['pass5'],z['changes_joint'],z['p90_m'],result['stats'][k]['reverse'])
    save('live-'+case,dict(source=src,schedule=case,samples=samples,
                             clock=signature.hexdigest() if case=='timed' else None,**result))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
