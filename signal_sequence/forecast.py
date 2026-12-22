"""Apply the lead model to a prefix only. Future offsets come from the survey bank."""
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from . import history as h,pair,early,update,prepare as p,predict


def version():
    return dict(training=early.version(),**{k:p.hashfile(p.HERE/(k+'.py')) for k in ('forecast','update')})


def trained():
    a=p.read('early-fit')
    if a['source']!=early.version() or a['weights']!=p.hashfile(early.MODEL):
        raise ValueError('Training mismatch')
    return a


def path(job,m):
    if job not in p.pm.jobs() or m not in ('full','sparse'):
        raise ValueError('Invalid forecast job')
    return p.OUT/f'early-{job[0]}-{job[2]}-{m}.npz'


def survey(year,files):
    rows=p.train(year,files)
    keys=h.channels(rows)
    return keys,h.join([early.row(w,keys) for w in rows])


def run(w,v,f,m,keys,bank,model):
    x=early.encode(w,v,f,np.arange(len(v)),keys,m)
    active=early.active(x)
    rows=np.flatnonzero(active)
    z=np.zeros((len(f),h.TOP),complex)
    mask=np.zeros(z.shape,bool)
    score=np.zeros(z.shape,'f4')
    delta=np.zeros_like(z)
    if len(rows):
        q=h.pick(x,rows)
        ix,raw,valid=h.shortlist(q,bank)
        for j in range(0,len(rows),128):
            sl=slice(j,j+128)
            i=rows[sl]
            ok=valid[sl]
            if not ok.any():
                continue
            feats=pair.features(h.pick(q,sl),bank,ix[sl],raw[sl],ok)
            values=np.zeros(ok.shape,'f4')
            values[ok]=model.predict(feats[ok]).clip(0.,1.)
            score[i]=values
            mask[i]=ok
            z[i]=np.where(ok,bank['z'][ix[sl]],0j)
            delta[i]=np.where(ok,bank['remaining'][ix[sl]],0j)
    return dict(z=z,remaining=delta,score=score,valid=mask,radio=active,events=update.packets(w,keys,m))


def main():
    a=trained()
    model=joblib.load(early.MODEL)
    files=p.ready()
    ctrl=p.c.load('control')
    src=version()
    out=dict(source=src,weights=a['weights'],files={},checks=0)
    year=None
    for i,job in enumerate(p.pm.jobs()):
        if job[0]!=year:
            year=job[0]
            keys,bank=survey(year,files)
        w=p.load(job,files)
        d=p.c.inputs(job,ctrl['files'])
        np.testing.assert_array_equal(d['fast'][:,2],d['full'][:,2])
        np.testing.assert_array_equal(w['v'][p.c.MODES.index('full')],w['v'][p.c.MODES.index('fast')])
        for m in ('full','sparse'):
            f=d[m][:,2]
            v=w['v'][p.c.MODES.index(m)]
            r=run(w,v,f,m,keys,bank,model)
            n=min(len(v)//2,128)
            check=run(predict.truncate(w,n),v[:n],f[:n],m,keys,bank,model)
            for k,b in check.items():
                np.testing.assert_allclose(b,r[k][:n],atol=1.e-6,rtol=0)
            out['checks']+=1
            here=path(job,m)
            np.savez(here,**r)
            out['files'][here.name]=p.hashfile(here)
        if i%10==0:
            print('walks',i+1,flush=True)
    if out['checks']!=126 or version()!=src or len(out['files'])!=126:
        raise ValueError('Incomplete forecasts')
    p.dump('forecasts',out)
    print('prefix checks',out['checks'])


def ready():
    a=p.read('forecasts')
    if a['source']!=version() or a['weights']!=trained()['weights']:
        raise ValueError('Mismatched forecast')
    return a


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
