"""Map-based motion correction with a no-change option. No development labels."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420.glide import cap
from . import control as c,atlas,train,evidence as e

KEYS=('inertial','joint')


def propose(layers,screen,v,models):
    n=len(screen)
    candidates={k:np.zeros(n,complex) for k in (*KEYS,'near')}
    gains={k+'_score':np.zeros(n) for k in KEYS}
    available=np.zeros(n,bool)
    for idx,(poses,x,ncol,ok,move) in e.batches(layers,screen,v,np.arange(n)):
        rows=idx[ok]
        if not len(rows):
            continue
        available[rows]=True
        candidates['near'][rows]=move[ok]*.5
        for k in KEYS:
            if k=='joint':
                features,z=x[ok],poses[ok]
            else:
                features,z=x[ok,:e.N_INERTIAL,:ncol],poses[ok,:e.N_INERTIAL]
            candidates[k][rows],gains[k+'_score'][rows]=e.actions(models[k],features,z)
    return dict(available=available,**candidates,**gains)


def render(screen,delta,score=None):
    out=screen.copy()
    pos=None
    shift=0j
    previous=None
    for t,(row,move) in enumerate(zip(screen,delta,strict=True)):
        z=complex(*row[:2])
        if previous!=row[2]:
            shift=0j
        elif score is None:
            shift=move
        else:
            # Require a gain over staying put and smooth the correction, not the step.
            use=score[t]>.06
            shift=.55*shift+.45*(.8*move if use else 0j)
            if abs(shift)<.02:
                shift=0j
        pos=z if pos is None else pos+cap(z+shift-pos,1.5)
        out[t,:2]=pos.real,pos.imag
        previous=row[2]
    return out


def views(s,q):
    return dict(baseline=s,near=render(s,q['near']),
                **{k:render(s,q[k],q[k+'_score']) for k in KEYS})


def path(job,m):
    c.file(job)
    if job not in c.pm.jobs() or m not in c.MODES:
        raise ValueError('Development only')
    return c.OUT/f'vote-{job[0]}-{job[2]}-{m}.npz'


def version():
    return dict(training=train.version(),predict=c.hashfile(c.HERE/'predict.py'))


def main():
    src=version()
    trained,models=train.trained()
    ctrl,fields=train.check()
    info=dict(source=src,weights=trained['weights'],checks=0,files={},counts={})
    trace={}
    for year in c.YEARS:
        layers=atlas.load(year,4,fields)
        for job in c.pm.jobs():
            if job[0]!=year:
                continue
            d=c.inputs(job,ctrl['files'])
            for j,m in enumerate(c.MODES):
                s,v=d[m],d['v'][j]
                q=propose(layers,s,v,models)
                if m=='fast':
                    n=len(s)//2
                    early=propose(layers,s[:n],v[:n],models)
                    for k in q:
                        np.testing.assert_allclose(early[k],q[k][:n],rtol=0,atol=1.e-7)
                    whole=views(s,q)
                    for k,a in views(s[:n],early).items():
                        np.testing.assert_allclose(a,whole[k][:n],rtol=0,atol=1.e-7)
                    info['checks']+=1
                p=path(job,m)
                np.savez(p,**q)
                info['files'][p.name]=c.hashfile(p)
                count=info['counts'].setdefault(m,Counter())
                count.update(ticks=len(s),available=int(q['available'].sum()),
                             **{k:int((q[k+'_score']>.06).sum()) for k in KEYS})
        print(year,info['counts']['fast'],flush=True)
    if version()!=src or info['checks']!=63 or len(info['files'])!=252:
        raise ValueError('Incomplete development run')
    c.save('predictions',info)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
