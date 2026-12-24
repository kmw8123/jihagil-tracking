"""Every grid in the two approved development schedules, without scoring labels."""
from collections import Counter
from contextlib import contextmanager
import json
import struct
import subprocess
from . import HERE,MODES,FEATURE_ATOL,LOC_ATOL,HEAD_ATOL,DISPLAY_ATOL,hashes,read,check

LIMITS=dict(feature=FEATURE_ATOL,location_m=LOC_ATOL,head=HEAD_ATOL,position_m=DISPLAY_ATOL)


@contextmanager
def worker(doc):
    import numpy as np
    with subprocess.Popen(['node',str(HERE/'check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as child:
        def send(data):
            child.stdin.write(struct.pack('<I',len(data)))
            child.stdin.write(data)
            child.stdin.flush()
        def ask(reset,clock,z,score):
            n=len(clock)
            m=(n+1)//2
            check(z.shape==score.shape==(m,8),'Grid shape')
            grid=np.stack([z.real,z.imag,score],axis=2)
            send(b''.join([struct.pack('<II',n,int(reset)),np.asarray(clock,'<f8').tobytes(),
                           np.asarray(grid,'<f8').tobytes()]))
            stem=8*(n*3+m*66)
            size=stem+(5824*4+13)*m
            raw=child.stdout.read(size)
            check(len(raw)==size,'Local pipe ended')
            screen=np.frombuffer(raw,'<f8',n*3).reshape(n,3)
            heads=np.frombuffer(raw,'<f8',m*40,n*3*8).reshape(m,40)
            loc=np.frombuffer(raw,'<c16',13*m,(n*3+m*40)*8).reshape(m,13)
            x=np.frombuffer(raw,'<f4',m*5824,stem).reshape(m,13,16,28)
            ok=np.frombuffer(raw,'u1',m*13,stem+m*5824*4).reshape(m,13)
            return screen,heads,loc,x,ok
        try:
            send(json.dumps(doc,separators=(',',':'),allow_nan=False).encode('utf8'))
            yield ask
        finally:
            child.stdin.close()
            check(child.wait(timeout=30)==0,'Local grid adapter failure')


def compare(d,ask,params,frozen=None):
    import numpy as np
    from temporal_live.parity import compare as compare_network
    counts=Counter()
    maxima=dict(feature=0.,location_m=0.)
    window=0
    def step(reset,b,loc,x,ok):
        # Only the grid and the six incumbent columns cross into JS. The Python
        # features, masks and proposed locations are reserved for comparison.
        nonlocal window
        m=(len(b)+1)//2
        part=slice(window,window+m)
        screen,heads,z,features,mask=ask(reset,b,d['z'][part],d['score'][part])
        window+=m
        check(np.isfinite(features).all() and np.isfinite(z).all(),'Nonfinite features or location')
        delta=np.abs(features-x)
        shift=abs(z-loc)
        maxima['feature']=max(maxima['feature'],float(delta.max()))
        maxima['location_m']=max(maxima['location_m'],float(shift.max()))
        counts.update(candidates=ok.size,features=x.size,different_mask=int((mask!=ok).sum()),
                      different_location=int((shift>LOC_ATOL).sum()),
                      different_feature=int((delta>FEATURE_ATOL).sum()),
                      different_bits=int(np.count_nonzero(delta[...,24:])),
                      different_rival=int(np.count_nonzero(delta[...,4:6])),
                      nonidentical_floats=int(np.count_nonzero(delta)))
        return screen,heads
    result,error=compare_network(d,step,params,frozen)
    check(window==len(d['z']),'Dropped observation')
    counts.update(result)
    maxima.update(head=error['head'],position_m=error['position'])
    return counts,maxima


def run():
    from temporal_live.parity import walks
    from temporal_vote import fit
    src=hashes()
    params=fit.load()['time']
    groups={}
    with worker(read('../temporal_vote/time')) as ask:
        for mode in MODES:
            totals=Counter()
            maxima={k:0. for k in LIMITS}
            for d,frozen in walks(mode):
                row,err=compare(d,ask,params,frozen)
                totals.update(row)
                for k,v in err.items():
                    maxima[k]=max(maxima[k],v)
                if totals['walks']%15==0:
                    print(mode,totals['walks'],maxima,flush=True)
            groups[mode]=dict(counts=dict(totals),max_abs=maxima)
            print(mode,groups[mode],flush=True)
            check(all(maxima[k]<=LIMITS[k] for k in LIMITS),'Numeric tolerance exceeded')
    check(src==hashes(),'Source changed during replay')
    return dict(source=src,groups=groups,tolerances=LIMITS)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        report=run()
    target=HERE/'parity.json'
    if target.exists():
        check(read('parity')==report,'Different aggregate')
    else:
        with target.open('x',encoding='utf8',newline='\n') as out:
            json.dump(report,out,indent=2,allow_nan=False)
            out.write('\n')
