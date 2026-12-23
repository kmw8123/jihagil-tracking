"""Matched prior and network comparison. Compare three reception cases at fixed motion."""
from collections import deque,Counter
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.online import cap,dot
from moving_grid import schedules as s,timed,read as older
from . import learn,predict,evaluate as e,quality,portable,stamp,save,check,SITES
g=s.g
CASES={'off':'schedule-off','timed':'timed','full':'schedule-full'}
PAIRS=(('recovery','graph'),('recovery','drawing'),('recovery','fusion'))


def version(case):
    return stamp('RADIO.md radio.py predict.py filter.py fit.json quality.py portable.py release.json '
                 '../moving_grid/'+CASES[case]+'.json')|learn.version()|{
        '../moving_grid/'+k:v for k,v in timed.version().items()}


def select(case,w,job,keys):
    if case=='timed':
        with np.load(g.p.aux.target(job),allow_pickle=False) as f:
            received=f['WIFI'][:,0].copy()
        w,_=timed.select(w,received)
    return s.r.select(w,keys,'off' if case=='off' else 'full')


def merge(a,z,center,instant,confidence,old):
    # Retain recovery during disagreement. Demand a stable, motion-adjusted offset.
    out=old.astype(float,copy=True)
    u=offset=velocity=0j
    shown=None
    floor=None
    n=0
    history=deque(maxlen=10)
    for j,(b,v,first,second,peak,q) in enumerate(zip(old,a['v'],z,center,instant,confidence,strict=True)):
        n+=1
        if not np.isfinite(b).all() or floor!=b[2]:
            u=offset=velocity=0j
            history.clear()
            floor=b[2]
        if not np.isfinite(b).all():
            continue
        u+=v
        point=complex(*b[:2])
        target=.5*(first+second)
        valid=abs(first-second)<4. and abs(peak-target)<5. and q>.10
        residual=target-u
        history.append((residual,valid))
        votes=[r for r,agree in history if agree and abs(r-residual)<3.5]
        error=abs(point-target)
        need=3 if error<7. else (5 if error<16. else 7)
        if valid and len(votes)>=need:
            delta=sum(votes)/len(votes)+u-point
            goal=cap(delta,38.)*(.34 if error<5. else .87)
        else:
            goal=0j
        offset+=cap(.30*(goal-offset),.8)
        if not goal and abs(offset)<.01:
            offset=0j
        if shown is None:
            shown=point
        d=point+offset-shown
        if offset and dot(velocity,d)<-.25*abs(velocity)*abs(d) and (
                abs(v)<.15 or dot(d,v)<.5*abs(v)*abs(d)):
            d=.22*d+.3*velocity+.30*v
        velocity=cap(d,n*1.5)
        shown+=velocity
        out[j,:2]=shown.real,shown.imag
        n=0
    return out


def views(a,p,fresh,graph,grid,atlas,model,layers):
    peak,power=atlas.decode(p,a['base'][:,2])
    z,q=peak[:,0],power[:,0]
    trail=s.field.replay(grid,p,a['base'],a['v'],fresh)
    previous=s.recover.apply(a|trail,z,q)
    tracks,x=predict.transition.replay(graph,p,a['base'],a['v'],fresh)
    data=a|tracks|dict(x_graph=x['graph'],x_near=x['near'],fresh=fresh)
    prob=model.predict(quality.features(data,layers)['drawing'])
    fusion=merge(a,quality.xy(tracks['raw_graph']),trail['z'],z,q,previous)
    return dict(prior=a['base'],recovery=previous,graph=tracks['graph'],raw_graph=tracks['raw_graph'],
                drawing=quality.display(data,prob),fusion=fusion)


def main(case):
    from passability import load
    src=version(case)
    files=predict.inputs('phone')
    model=portable.load('research')
    ref=older(CASES[case])
    grade=e.Grade('phone')
    samples=Counter()
    for site in SITES:
        layers=load(site)
        net=s.r.load(site)
        grid,keys=g.survey(g.p.train(site,files[0]),net,'research')
        atlas=s.Atlas(net)
        graph=predict.transition.Map(learn.load(site),net)
        for i,w,b in predict.data('phone',site,*files):
            a={k:b[k] for k in ('t','v','base')}
            job=(site,'validation',i)
            obs=select(case,g.inputs(w,'research'),job,keys)
            p,fresh=predict.score_stream(obs,a,net,'research',keys)
            samples.update(ticks=len(p),walks=1,times=len(np.unique(obs['time'])),
                           ticks_with_reception=int(fresh.sum()),wifi=int((obs['kind']==0).sum()),
                           ble=int((obs['kind']==1).sum()))
            out=views(a,p,fresh,graph,grid,atlas,model,layers)
            n=len(p)//2
            short=views({k:v[:n] for k,v in a.items()},p[:n],fresh[:n],graph,grid,atlas,model,layers)
            for k,v in short.items():
                np.testing.assert_allclose(out[k][:n],v,rtol=0.,atol=1.e-7)
            grade.add(site,i,b,out)
        print(case,site,grade.walks,flush=True)
    r=grade.result(PAIRS)
    check(samples==ref['samples'] and src==version(case) and files==predict.inputs('phone')
          and all(r['values'][k]==ref['values'][k] for k in ('recovery','prior')),'Changed receiver')
    for k,row in r['values'].items():
        z=row['scores']
        print(case,k,z['pass3'],z['pass5'],z['p90_m'],r['stats'].get(k,{}).get('reverse'),flush=True)
    save('radio-'+case,dict(source=src,schedule=case,samples=samples,**r))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
