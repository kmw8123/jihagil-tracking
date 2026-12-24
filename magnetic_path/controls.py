"""Re-index the same survey twice without fitting on development data."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import evaluate as ev,field,model as m,MODES,check,read,stamp,save


def controls(r):
    forward={k:v[~r['reverse']] for k,v in r.items()}
    rng=np.random.default_rng(714259)
    order=np.arange(len(r['z']))
    for floor in np.unique(r['floor']):
        for d in field.DEPTHS:
            for rev in (False,True):
                i=np.flatnonzero((r['floor']==floor)&(r['depth']==d)&(r['reverse']==rev))
                if len(i)>1:
                    j=rng.permutation(i)
                    order[j]=np.roll(j,1)
    check(np.array_equal(np.sort(order),np.arange(len(order))),'Invalid negative control')
    return dict(forward=forward,shuffled=r|dict(field=r['field'][order])),int(np.sum(order!=np.arange(len(order))))


def play(atlas,a,view,base,mag,ok,predict,cut,n):
    inp={k:a[k][:(n+1)//2] if k in ('z','score') else a[k][:n] for k in ('z','score','s','t','v')}
    data=m.inputs(atlas,inp,view[:n],base[:n],mag[:n],ok[:n])
    q=m.choose(data,predict)
    return m.display(inp,base[:n],q,cut)[0],q


def run(mode,bank):
    p=ev.fit.sv.rt.p
    outside=mode=='external'
    ready=ev.site17.ready if outside else p.ready
    src=ready()
    sites={}
    records=[]
    checks=0
    def predict(x):
        return ev.trees.predict(bank['model'],x)
    for s,i,a,view,base,origin in ev.control.prior.inputs(mode):
        if s not in sites:
            rows=ev.site17.training(s,src) if outside else p.train(s,src)
            parts=[field.routes(w) for w in rows]
            r={k:np.concatenate([piece[k] for piece in parts]) for k in parts[0]}
            docs,changed=controls(r)
            atlases={k:field.Atlas([part]) for k,part in docs.items()}
            sites[s]=dict(walks=len(rows),total=len(r['z']),forward=len(docs['forward']['z']),changed=changed)
            print(mode,s,sites[s],flush=True)
        check(s==next(reversed(sites)),'Unexpected order')
        if outside:
            w=ev.site17.load(s,ev.site17.codes(s,'validation')[i],src)
        else:
            w=p.load((s,'validation',i),src)
        check(not {'mark','POSI','z'}&set(w),'Query contains markers')
        np.testing.assert_allclose(w['t'],a['t'],rtol=0.,atol=1.e-6)
        paths={'previous':base}
        for name,atlas in atlases.items():
            args=(atlas,a,view,base,w['mag'],w['valid'],predict,bank['threshold'])
            paths[name],q=play(*args,len(base))
            end=len(base)//2
            pre,short=play(*args,end)
            for x,y in zip(q,short,strict=True):
                np.testing.assert_array_equal(x[:end],y)
            np.testing.assert_array_equal(paths[name][:end],pre)
            checks+=1
        records.append((s,i,a['t'],origin,paths,q))
    check(src==ready() and checks==(18 if outside else 126),'Incomplete control')
    # The common grader also computes an instantaneous diagnostic for its last arm.
    # Omit that unpaired diagnostic from this comparison of rendered positions.
    stats=ev.control.grade(mode,records,bank['threshold'])
    for g in stats['groups'].values():
        g['scores'].pop('instant')
        g['delta'].pop('instant')
    return dict(sites=sites,checks=checks,**stats)


def main(mode):
    check(mode in MODES,'Development only')
    kind='phone' if mode=='phone' else 'research'
    src=ev.version(mode,kind)
    primary=read('result-'+mode)
    check(src==primary['source'],'Stale control')
    src.update(stamp('controls.py CONTROLS.md result-'+mode+'.json'))
    bank=read('weights-'+kind)
    stats=run(mode,bank)
    check(src==stamp(' '.join(src)),'Inputs changed')
    save('controls-'+mode,dict(source=src,mode=mode,threshold=bank['threshold'],**stats))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
