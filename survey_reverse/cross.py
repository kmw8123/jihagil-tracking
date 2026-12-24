"""Paired post hoc control for a change in signal training vs a change in display gain."""
import sys
from collections import defaultdict
import numpy as np
from altitude_transfer import study as pressure
from corridor_posterior import evaluate
from yaw_anchor import motion
from . import replay,fusion,check,read,stamp,save

ARMS=('previous','ordinary','augmented','blend','damp')


def version(mode):
    return fusion.version(mode)|stamp('COMBO.md cross.py fusion-'+mode+'.json '
        '../altitude_transfer/aggregate.json ../altitude_transfer/pressure.py ../altitude_transfer/study.py')


def relative(b,w):
    result={'previous':b}
    data={k:w[k] for k in fusion.FEATURES}
    for name,tag in [('ordinary','previous'),('augmented','augmented'),('blend','blend')]:
        q=data|dict(raw_augmented=w['raw_'+tag],q_augmented=w['q_'+tag])
        result[name]=fusion.apply(b,q,'follow')
    result['damp']=damp(result['augmented'])
    return result


def damp(r):
    a=r.copy()
    last=-1
    velocity=0j
    point=None
    for i,x in enumerate(r):
        if not np.isfinite(x).all():
            velocity=0j
            continue
        z=complex(*x[:2])
        if point is None:
            point=z
        else:
            step=fusion.cap(z-point,1.5*(i-last))
            if i==last+1 and x[2]==r[last,2] and motion.reverse(velocity,step):
                step=0j
            point+=step
            velocity=step
            a[i,:2]=point.real,point.imag
        last=i
    return a


def levels():
    rows=defaultdict(list)
    for s in pressure.site.SITES:
        list(pressure.channel(s,'train',rows))
    models,meta=pressure.fit(rows)
    check(meta==read('../altitude_transfer/aggregate')['training'],'Height control')
    manifest=pressure.site.ready()
    alt={}
    for s in pressure.site.SITES:
        for i,(code,p) in enumerate(pressure.channel(s,'validation',None)):
            w=pressure.site.load(s,code,manifest)
            alt[s,i]=(w['t'],p,w['start'][3],models[s],meta['choice'])
    return alt


def prepare(mode):
    paths=[]
    enriched=[]
    extra=mode=='external'
    data=levels() if extra else {(s,i):d for s,i,d in fusion.inputs.rows(mode,fusion.inputs.ready())}
    for s,i,w in replay.rows(mode):
        d=data.pop((s,i))
        b=w['previous'] if extra else d['base']
        np.testing.assert_allclose(d[0] if extra else d['t'],w['t'],rtol=0.,atol=1.e-7)
        out=relative(b,w)
        n=len(b)//2
        early=relative(b[:n],{k:x[:n] for k,x in w.items() if k!='origin'})
        for key,r in out.items():
            np.testing.assert_allclose(r[:n],early[key],rtol=0.,atol=1.e-7,equal_nan=True)
        row=dict(t=w['t'],origin=w['origin'],base=b)
        paths.append((s,i,row,out))
        if extra:
            t,p,start,model,choice=d
            f=pressure.correct(t,b,p,start,model,choice)[:,2]
            part=pressure.correct(t[:n],b[:n],p[p[:,0]<=t[n-1]],start,model,choice)
            np.testing.assert_array_equal(f[:n],part[:,2])
            views={}
            for k,r in out.items():
                a=r.copy()
                a[:,2]=f
                views[k]=a
            enriched.append((s,i,row|dict(base=views['previous']),views))
    check(not data,'Unused walks')
    return paths,enriched


def main(mode):
    src=version(mode)
    rows,corrected=prepare(mode)
    groups={'original':evaluate.compare(rows)}
    if corrected:
        groups['altitude']=evaluate.compare(corrected)
    for name,r in groups.items():
        evaluate.report(name,r)
    prior=read('fusion-'+mode)
    check(prior['groups']['all']['follow']==groups['original']['groups']['all']['augmented'],'Paired outputs')
    check(src==version(mode),'Source changed')
    save('cross-'+mode,dict(source=src,groups=groups))


if __name__=='__main__':
    main(sys.argv[1])
