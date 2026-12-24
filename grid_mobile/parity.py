"""Compute candidate stages in both runtimes using the frozen development split."""
from collections import Counter
from contextlib import contextmanager
import json
import struct
import subprocess
from . import HERE,read,check,hashes,save


@contextmanager
def worker(doc):
    import numpy as np
    with subprocess.Popen(['node',str(HERE/'check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as child:
        def send(data):
            child.stdin.write(struct.pack('<I',len(data)))
            child.stdin.write(data)
            child.stdin.flush()

        def ask(bank,mats,aux):
            m,n=mats[0].shape
            k=min(8,n)
            cell=np.column_stack([bank.z.real,bank.z.imag,bank.count,bank.ok])
            pack=lambda a:np.asarray(a,dtype='<f8',order='C').tobytes()
            send(b''.join((struct.pack('<II',n,m),pack(cell),pack(np.column_stack(aux)),
                           pack(np.stack(mats,axis=1)))))
            size=m*k*36*8
            data=child.stdout.read(size)
            check(len(data)==size,'Grid pipe ended')
            return np.frombuffer(data,'<f8').reshape(m,k,36)
        try:
            send(json.dumps(doc,separators=(',',':'),allow_nan=False).encode('utf8'))
            yield ask
        finally:
            child.stdin.close()
            check(child.wait(timeout=30)==0,'Grid replay adapter failed')


def compare(bank,mats,aux,model,ask):
    import numpy as np
    from route_transfer import field
    z,ok,x=field.shortlist(bank,mats,aux)
    out=ask(bank,mats,aux)
    check(np.isfinite(out).all(),'Nonfinite grid outputs')
    raw=np.zeros_like(out[:,:,3])
    if ok.any():
        raw[ok]=model.predict(x[ok])
    target=raw.clip(0.,1.).astype('f4')
    delta=abs(out[:,:,5:]-x)
    error=abs(out[:,:,3]-raw)
    c=Counter(slots=ok.size,valid=int(ok.sum()),features=x.size,
              different_xy=int(((out[:,:,0]!=z.real)|(out[:,:,1]!=z.imag)).sum()),
              different_mask=int((ok!=out[:,:,2]).sum()),
              different_feature=int(np.count_nonzero(delta)),
              different_raw=int((error>1.e-12).sum()),
              different_score=int((target!=out[:,:,4]).sum()))
    maxima=dict(feature=float(delta.max()),raw=float(error.max()))
    return c,maxima,out


def replay(w,d,atlas,model,ask):
    import numpy as np
    from route_transfer import field
    check('mark' not in w and 'z' not in w and np.array_equal(w['t'],d['t']),'Unexpected query')
    q=field.profile(w,d['v'],d['s'][:,2],atlas[0],True)
    check(np.array_equal(q['tick'],np.arange(0,len(w['t']),2)),'Unexpected tick schedule')
    n=len(q['tick'])
    counts=Counter(walks=1,ticks=len(w['t']),windows=n)
    peaks=dict(feature=0.,raw=0.)
    pred={k:np.zeros_like(d[k]) for k in ('z','score','strength')}
    covered=np.zeros(n,bool)
    for level,bank in atlas[1].items():
        ix=np.flatnonzero(q['floor']==level)
        cache={}
        for start in range(0,len(ix),48):
            ids=ix[start:start+48]
            check(not covered[ids].any(),'Repeated grid')
            covered[ids]=True
            mats,aux=field.stack(q,ids,bank,cache)
            c,errors,out=compare(bank,mats,aux,model,ask)
            counts.update(c)
            for key in peaks:
                peaks[key]=max(peaks[key],errors[key])
            j,k=np.nonzero(out[:,:,2])
            pred['z'][ids[j],k]=out[j,k,0]+1j*out[j,k,1]
            pred['score'][ids[j],k]=out[j,k,4]
            pred['strength'][ids[j],k]=out[j,k,5]
    counts.update(unmapped=int((~covered).sum()),empty=int((pred['score']<=0).all(1).sum()),
                  different_frozen=int(sum(np.count_nonzero(pred[k]!=d[k]) for k in pred)))
    return counts,peaks

def run():
    import numpy as np
    from corridor_posterior import inputs
    from route_transfer import infer,train,site17,field
    from .export import export
    src=hashes()
    doc=read('joint')
    check(doc==export(),'Portable model changed')
    model=train.ready()[1]['joint']
    source=infer.p.ready()
    ext=site17.ready()
    frozen=infer.frozen()
    downstream=inputs.ready()
    groups={}
    with worker(doc) as ask:
        for mode in ('research','external'):
            seen=set()
            previous=None
            totals=Counter()
            maxima=dict(feature=0.,raw=0.)
            for site,i,prior in inputs.rows(mode,downstream):
                check((site,i) not in seen,'Repeated input')
                seen.add((site,i))
                if previous!=site:
                    if mode=='external':
                        survey=site17.training(site,ext)
                        queries=site17.codes(site,'validation')
                    else:
                        survey=infer.p.train(site,source)
                    atlas=field.build(survey)
                    previous=site
                w=(site17.load(site,queries[i],ext) if mode=='external'
                   else infer.p.load((site,'validation',i),source))
                d=infer.get(site,i,mode,frozen)
                check(all(np.array_equal(d[k],prior[k]) for k in ('t','z','score')),
                      'Downstream evidence mismatch')
                c,error=replay(w,d,atlas,model,ask)
                totals.update(c)
                for k in maxima:
                    maxima[k]=max(maxima[k],error[k])
                if len(seen)==1 or len(seen)%10==0:
                    print(mode,len(seen),dict(totals),maxima,flush=True)
            groups[mode]=dict(counts=dict(totals),max_abs=maxima)
            print(mode,groups[mode],flush=True)
    check(src==hashes(),'Source changed during replay')
    return dict(source=src,raw_atol=1.e-12,groups=groups)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        report=run()
        from .verify import verify
        print(verify(report))
        save('parity',report)
