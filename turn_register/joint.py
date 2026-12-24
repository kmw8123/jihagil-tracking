"""Blend existing independent registration and multi-floor predictions, preserve the radio floor."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from route_evidence.motion import follow
from route_transfer.online import cap
from . import cache,chain,read,save,check,stamp,LOCAL,digest

ARMS=('previous','slow','half','ordered','residual','map')


def version():
    return stamp('CROSS.md joint.py chain.json radio.json ../route_evidence/motion.py '
                 '../route_transfer/online.py views.json')


def sealed(name):
    check(name in ('chain','radio','combined'),'Invalid group')
    path=LOCAL/(name+'.json')
    check(read(name)['index']==digest(path),'Prediction index drift')
    files=json.loads(path.read_text('utf8'))
    check(len(files)==9,'Nine tracks expected')
    for s in cache.site.SITES:
        for i,_ in enumerate(cache.site.codes(s,'validation')):
            f=LOCAL/f'{name}-{s}-{i}.npz'
            check(digest(f)==files[f.name],'Replay changed')
            with np.load(f,allow_pickle=False) as a:
                yield s,i,dict(a)


def limit(a):
    result=a.copy()
    last=None
    for i,r in enumerate(a):
        if not np.isfinite(r).all():
            continue
        target=complex(*r[:2])
        prev=target if last is None else prev+cap(target-prev,1.5*(i-last))
        result[i,:2]=prev.real,prev.imag
        last=i
    return result


def run(b,shape,ordered,q):
    for x in (b,shape,ordered):
        check(x.shape==q.shape and np.array_equal(np.isfinite(x),np.isfinite(q)),'Coverage')
    higher=b.copy()
    higher[:,2]=q[:,2]
    valid=b[:,2]==q[:,2]
    raw=shape.copy()
    raw[~valid]=q[~valid]
    agree=ordered.copy()
    agree[~valid]=q[~valid]
    adjust=q.copy()
    adjust[valid,:2]+=.7*(shape[valid,:2]-b[valid,:2])
    return dict(previous=q,slow=follow(higher,q,'heading'),
                half=limit((q+raw)*.5),ordered=limit((q+agree)*.5),
                residual=follow(higher,adjust,'heading'),map=limit(raw))


def main():
    src=version()
    files={}
    for (s,i,a),(site,j,r) in zip(sealed('chain'),sealed('radio'),strict=True):
        check((s,i)==(site,j),'Different ordering')
        for key in ('t','origin'):
            np.testing.assert_array_equal(a[key],r[key])
        def replay(n):
            return run(a['previous'][:n],a['shape'][:n],a['consensus'][:n],r['brake'][:n])
        outputs=replay(None)
        n=len(a['t'])//2
        for tag,h in replay(n).items():
            cache.study.validate_display(r['brake'],outputs[tag])
            np.testing.assert_allclose(h,outputs[tag][:n],rtol=0.,atol=1e-8,equal_nan=True)
        file=LOCAL/f'combined-{s}-{i}.npz'
        files[file.name]=cache.bank.store(file,dict(t=a['t'],origin=a['origin'],**outputs))
    check(len(files)==9 and src==version(),'Display drift')
    save('combined',dict(source=src,walks=len(files),cuts=len(files),index=cache.lock('combined',files)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
