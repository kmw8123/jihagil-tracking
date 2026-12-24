"""Replay private, scrubbed development arrays through a local binary pipe."""
from collections import Counter
from contextlib import contextmanager
import json
import struct
import subprocess
from . import HERE,read,check,hashes,save

LIMIT=48
METRICS=('history','through_candidates')


@contextmanager
def worker():
    import numpy as np
    with subprocess.Popen(['node',str(HERE/'check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as child:
        def send(data):
            child.stdin.write(struct.pack('<I',len(data)))
            child.stdin.write(data)
            child.stdin.flush()

        def packet(*parts):
            send(b''.join(np.asarray(a,dtype='<f8',order='C').tobytes() for a in parts))

        def survey(banks):
            for index,f in enumerate(banks.values(),1):
                w=f.radio['wifi']
                h=f.radio['ble']
                packet([1,index,f.n,w.shape[1],h.shape[1],len(f.keys)],
                       np.column_stack([f.z.real,f.z.imag,f.count,f.ok]),f.mag,w,h,
                       np.column_stack([f.keys,f.ref,f.weight]))

        def ask(index,n,q,ids):
            w=q['wifi'][ids]
            h=q['ble'][ids]
            u=q['u'][ids]
            m=len(ids)
            check(q['mag'].shape[1]==3,'Expected three field dimensions')
            packet([2 if ids[0]==0 else 3,index,n,w.shape[1],h.shape[1],m],
                   np.column_stack([q['start'][ids],q['arc'][ids],q['ok'][ids],u.real,u.imag,
                                    q['mag'][ids],w,h]))
            stride=39+n
            size=m*(8*stride+28*n)
            raw=child.stdout.read(size)
            check(len(raw)==size,'History pipe ended')
            a=np.frombuffer(raw,'<f8',m*stride).reshape(m,stride)
            b=np.frombuffer(raw,'<f4',m*7*n,m*stride*8).reshape(m,7,n)
            check(np.isfinite(a).all() and np.isfinite(b).all(),'Nonfinite history')
            rank=a[:,5:29].reshape(m,8,3)
            pred=dict(z=rank[:,:,0]+1j*rank[:,:,1],score=rank[:,:,2],strength=a[:,29:37])
            return [a[:,39:],*b.transpose(1,0,2)],a[:,:5],pred,a[:,37:39].copy()

        try:
            send(json.dumps(read('../grid_mobile/joint'),separators=(',',':'),
                            allow_nan=False).encode('utf8'))
            yield survey,ask
        finally:
            child.stdin.close()
            check(child.wait(timeout=30)==0,'Grid history adapter failed')


def compare(q,banks,ask,forecast=None):
    import numpy as np
    from route_transfer import field
    n=len(q['tick'])
    check(np.array_equal(q['tick'],np.arange(n)*2),'Unexpected observation schedule')
    lookup={level:j for j,level in enumerate(banks,1)}
    active=np.array([lookup.get(k,0) for k in q['floor']])
    cache={index:{} for index in lookup.values()}
    c=Counter(walks=1,windows=n,unmapped=int((active==0).sum()),
              no_signal=int((~(q['ok']|q['wifi'].any(1)|q['ble'].any(1))).sum()),
              changed=int(np.count_nonzero(np.diff(q['start']))))
    error=dict(matrices=0.,aux=0.)
    timings=[]
    left=0
    while left<n:
        index=active[left]
        floor=banks[q['floor'][left]] if index else None
        right=left+1
        while right<min(n,left+LIMIT) and active[right]==index:
            right+=1
        ids=np.arange(left,right)
        mats,aux,pred,ns=ask(index,0 if not index else floor.n,q,ids)
        timings.append(ns)
        if index:
            ref,extra=field.stack(q,ids,floor,cache[index])
            target=np.column_stack(extra)
            c.update(cells=ref[0].size,matrix_values=8*ref[0].size,aux_values=target.size,
                     different_aux=int((target!=aux).sum()),zero_support=int((aux[:,1]==0).sum()))
            error['aux']=max(error['aux'],float(abs(target-aux).max()))
            for j,(x,y) in enumerate(zip(mats,ref,strict=True)):
                c.update(different_signal=0,different_stack=0)
                c['different_signal' if j>=6 else 'different_stack']+=int((x!=y).sum())
                error['matrices']=max(error['matrices'],float(abs(x-y).max()))
        else:
            check(not aux.any() and all(not a.any() for a in pred.values()),'Guessed missing floor')
        if forecast is not None:
            c.update(different_frozen=int(sum(np.count_nonzero(pred[k]!=forecast[k][ids])
                                              for k in pred)))
        c.update(empty=int((pred['score']<=0).all(1).sum()))
        left=right
    return c,error,np.vstack(timings)


def summarize(times):
    import numpy as np
    data=np.vstack(times)/1.e6
    return {k:dict(zip(('p50','p95','p99','max'),
                        map(float,np.percentile(data[:,i],[50,95,99,100])),strict=True))
            for i,k in enumerate(METRICS)}

def run():
    import numpy as np
    from corridor_posterior import inputs
    from route_transfer import infer,site17,field
    from grid_mobile.verify import verify as previous_verify
    src=hashes()
    previous_verify()
    source=infer.p.ready()
    ext=site17.ready()
    frozen=infer.frozen()
    downstream=inputs.ready()
    groups={}
    overall=[]
    with worker() as (survey,ask):
        for mode in ('research','external'):
            seen=set()
            previous=None
            totals=Counter()
            times=[]
            maxima=dict(matrices=0.,aux=0.)
            for site,i,prior in inputs.rows(mode,downstream):
                check((site,i) not in seen,'Repeated input')
                seen.add((site,i))
                if previous!=site:
                    if mode=='external':
                        rows=site17.training(site,ext)
                        queries=site17.codes(site,'validation')
                    else:
                        rows=infer.p.train(site,source)
                    keys,banks=field.build(rows)
                    survey(banks)
                    previous=site
                w=(site17.load(site,queries[i],ext) if mode=='external'
                   else infer.p.load((site,'validation',i),source))
                d=infer.get(site,i,mode,frozen)
                check('mark' not in w and 'z' not in w and np.array_equal(w['t'],d['t']),
                      'Unexpected development input')
                check(all(np.array_equal(d[k],prior[k]) for k in ('t','z','score')),
                      'Downstream evidence mismatch')
                q=field.profile(w,d['v'],d['s'][:,2],keys,True)
                c,error,ns=compare(q,banks,ask,d)
                times.append(ns)
                c.update(ticks=len(w['t']))
                totals.update(c)
                for k in maxima:
                    maxima[k]=max(maxima[k],error[k])
                if len(seen)==1 or len(seen)%15==0:
                    print(mode,len(seen),dict(totals),maxima,flush=True)
            overall.extend(times)
            groups[mode]=dict(counts=dict(totals),max_abs=maxima,latency_ms=summarize(times))
            print(mode,groups[mode],flush=True)
    check(src==hashes(),'Source changed during replay')
    return dict(source=src,groups=groups,latency_ms=summarize(overall))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        report=run()
        from .verify import verify
        print(verify(report))
        save(report)
