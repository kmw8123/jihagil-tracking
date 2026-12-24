"""Private little-endian subprocess pipes. No individual results or scores are exported."""
from contextlib import contextmanager
from collections import Counter
import json,struct,subprocess
from . import HERE,MODES,HEAD_ATOL,DISPLAY_ATOL,check,hashes,read


@contextmanager
def worker(model):
    import numpy as np
    with subprocess.Popen(['node',str(HERE/'check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as child:
        def send(data):
            child.stdin.write(struct.pack('<I',len(data)))
            child.stdin.write(data)
            child.stdin.flush()
        def step(first,b,loc,x,ok):
            n=len(b)
            m=(n+1)//2
            payload=b''.join([struct.pack('<II',n,int(first)),
                np.asarray(b,dtype='<f8').tobytes(),np.asarray(loc,dtype='<c16').tobytes(),
                np.asarray(x,dtype='<f4').tobytes(),np.asarray(ok,dtype='u1').tobytes()])
            send(payload)
            size=8*(n*3+m*40)
            reply=child.stdout.read(size)
            check(len(reply)==size,'JS adapter failed')
            v=np.frombuffer(reply,'<f8')
            return v[:3*n].reshape(n,3),v[3*n:].reshape(m,40)
        try:
            send(json.dumps(model,separators=(',',':'),allow_nan=False).encode('utf8'))
            yield step
        finally:
            child.stdin.close()
            check(child.wait(timeout=30)==0,'JS runtime error')


def compare(d,step,params,frozen=None):
    import numpy as np
    from temporal_vote import frames,network,controller
    b=d['base']
    n=len(b)
    clock=np.column_stack((b,d['v'].real,d['v'].imag,d['reference']))
    tally=Counter(walks=1,ticks=n,missing=int((~np.isfinite(b).all(1)).sum()))
    worst=dict(head=0.,position=0.)
    shown=np.empty_like(b)
    locs=[]
    gains=[]
    offset=0
    for x,loc,ok in frames.batches(d,np.arange(0,n,2)):
        end=min(n,offset+2*len(x))
        position,response=step(offset==0,clock[offset:end],loc,x,ok)
        shown[offset:end]=position
        offset=end
        truth=np.zeros((*ok.shape,3),float)
        truth[:,:,0]=-2.
        truth[ok]=network.predict('time',params,x[ok])
        estimates=response[:,1:].reshape(truth.shape)
        check(np.isfinite(estimates).all() and np.array_equal(truth[~ok],estimates[~ok]),'Mask')
        gap=float(np.max(abs(truth-estimates)))
        worst['head']=max(gap,worst['head'])
        winner=truth[:,:,0].argmax(1)
        js=estimates[:,:,0].argmax(1)
        check(np.array_equal(response[:,0],js),'Winning index inconsistent')
        row=np.arange(len(x))
        value=truth[row,winner,0]
        alt=estimates[row,js,0]
        locs.append(loc[row,winner])
        gains.append(value)
        tally.update(windows=len(x),valid=int(ok.sum()),heads=3*int(ok.sum()),
                     empty=int((~ok.any(1)).sum()),over=int((value>.30).sum()),
                     different_index=int((js!=winner).sum()),
                     different_threshold=int(((value>.30)!=(alt>.30)).sum()),
                     different_vote=int(((js!=winner)&((value>.30)|(alt>.30))).sum()))
    exact=controller.apply(d,(np.concatenate(locs),np.concatenate(gains)),True)
    if frozen is not None:
        check(np.array_equal(exact,frozen,equal_nan=True),'Frozen display changed')
    check(offset==n and np.array_equal(np.isfinite(shown),np.isfinite(exact))
          and np.array_equal(shown[:,2],b[:,2],equal_nan=True),'Missing/floor mismatch')
    good=np.isfinite(exact).all(1)
    diff=np.linalg.norm(shown[good,:2]-exact[good,:2],axis=1)
    worst['position']=float(diff.max(initial=0.))
    tally.update(different_position=int((diff>DISPLAY_ATOL).sum()))
    return tally,worst


def walks(mode):
    import numpy as np
    from temporal_vote import replay
    from corridor_posterior import inputs,field
    frozen=replay.frozen(mode)
    for (s,i,w),(site,num,prior,paths) in zip(inputs.rows(mode,inputs.ready()),frozen,strict=True):
        check((s,i)==(site,num) and np.array_equal(w['t'],prior['t']) and
              np.array_equal(w['origin'],prior['origin']),'Clock mismatch')
        data=field.stream(w,len(w['t']))
        if mode=='research':
            check(np.array_equal(data['base'],prior['base'],equal_nan=True),'Different incumbent')
        data['base']=prior['base']
        yield data,paths['cautious']


def run():
    from temporal_vote import fit
    stamp=hashes()
    params=fit.load()['time']
    groups={}
    with worker(read('../temporal_vote/time')) as step:
        for mode in MODES:
            counts=Counter()
            maxima=dict(position=0.,head=0.)
            for d,expected in walks(mode):
                row,error=compare(d,step,params,expected)
                counts.update(row)
                for k,v in error.items():
                    maxima[k]=max(maxima[k],v)
                if counts['walks']%15==0:
                    print(mode,dict(counts),maxima,flush=True)
            groups[mode]=dict(counts=dict(counts),max_abs=maxima)
            print(mode,groups[mode],flush=True)
            check(maxima['head']<=HEAD_ATOL,'Candidate tolerance')
    check(stamp==hashes(),'Changed dependencies')
    return dict(source=stamp,head_atol=HEAD_ATOL,display_atol_m=DISPLAY_ATOL,groups=groups)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        report=run()
    path=HERE/'parity.json'
    if path.exists():
        check(read('parity')==report,'Results changed')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')
