"""Run the same anchor-free hypothesis scorer on four frozen development streams."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from motion_consistency import control as ctl,fit
from motion_consistency.evaluate import inputs as verified_matches
from . import train,pool
from .crossfit import HERE,OUT,hashfile,verified,read

MODES=ctl.ARMS


def initialize(w,old,new):
    f=w['screen'][:,2]
    ok=np.isfinite(w['screen']).all(1)&~w['take']&(f==w['level'])
    return pool.inputs(w['active'],f,~ok,w['fix'],old,new)


def batch(d,t,anchors,models,short):
    h=pool.history(d,t,short)
    z,g,ok=pool.early(h)
    if not np.isfinite(anchors[d['ok'][t]]).all():
        raise ValueError('Unusable anchor')
    s=np.where(d['ok'][t,None],anchors,0j)
    points=np.c_[z,s]
    scale=np.c_[g,np.zeros_like(s)]
    x,first,last=pool.evidence(h,points,scale)
    valid=np.c_[ok,np.ones(s.shape,bool)]&(first>=1)&(last>=1)
    scores=[]
    name='short' if short else 'long'
    for kind in ('route','session'):
        a=np.zeros_like(first,dtype='f4')
        if valid.any():
            a[valid]=models[kind+'_'+name].predict(x[valid]).clip(0.,1.)
        scores.append(a)
    # A missing anchor match is zero local evidence, not certainty of an error.
    return dict(z=z,g=g,ok=ok&(first[:,:z.shape[1]]>=2)&(last[:,:z.shape[1]]>=1),
                old=first.astype('u1'),recent=last.astype('u1'),route=scores[0],session=scores[1],
                usable=d['ok'][t])


def score(d,screens,models,short=False):
    rows=[]
    for start in range(0,len(screens),160):
        i=np.arange(start,min(len(screens),start+160))
        rows.append(batch(d,i,screens[i],models,short))
    return {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}


def select(b,j):
    n=b['z'].shape[1]
    return {k:(np.c_[v[:,:n],v[:,n+j]] if k in ('old','recent','route','session') else v)
            for k,v in b.items()}


def file(job,mode,short):
    if job not in ctl.pm.jobs() or mode not in MODES:
        raise ValueError('Development only')
    return OUT/f"pool-{job[0]}-{job[2]}-{mode}-{'short' if short else 'long'}.npz"


def signature():
    return dict(scores=hashfile(HERE/'score.py'),training=train.signature())


def predictions():
    data=read('predictions')
    if data['source']!=signature() or data['model']!=train.trained()[0]['weights']:
        raise ValueError('Changed scoring recipe')
    return data['files']


def main():
    controls=ctl.load_control()
    _,old=ctl.setup()
    files,relative=verified_matches()
    meta,models=train.trained()
    log=dict(source=signature(),model=meta['weights'],relative=relative['model'],files={},frames=0)
    for idx,job in enumerate(ctl.pm.jobs()):
        a=ctl.prediction(job,old)
        b=verified(fit.path(job),files)
        for modes in [('full','fast'),('sparse',),('none',)]:
            w=[verified(ctl.path(job,m),controls) for m in modes]
            if len(modes)>1:
                for k in ['active','level','take','fix']:
                    np.testing.assert_array_equal(w[0][k],w[1][k])
                np.testing.assert_array_equal(w[0]['screen'][:,2],w[1]['screen'][:,2])
            d=initialize(w[0],a,b)
            screens=np.column_stack([ctl.pos(x['screen']) for x in w])
            if modes[0]=='none' and d['q'].any():
                raise ValueError('Leaked RF')
            for short in (False,True):
                p=score(d,screens,models,short)
                for j,m in enumerate(modes):
                    dest=file(job,m,short)
                    np.savez(dest,**select(p,j))
                    log['files'][dest.name]=hashfile(dest)
        log['frames']+=len(a['level'])
        if idx%10==9:
            print('scored',idx+1,log['frames'],flush=True)
    if signature()!=log['source'] or len(log['files'])!=504 or log['frames']!=56533:
        raise ValueError('Incomplete scoring')
    (OUT/'predictions.json').write_text(json.dumps(log,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
