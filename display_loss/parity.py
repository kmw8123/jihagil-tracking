"""Compare streaming forecasts with Python via anonymous pipes, without labels."""
from base64 import b64encode, b64decode
from collections import Counter
from contextlib import contextmanager
import json
import subprocess
import numpy as np
from threadpoolctl import threadpool_limits

from . import HERE, MODES, FACTORS, read, stamp, save, check
from . import network, prepare

# Absolute errors. Position and offset differences are Euclidean metres.
ATOL = dict(selected=1.e-7, full=1.e-7, direct=1.e-7, shift=1.e-10, keep=1.e-11, prob=1.e-11)
FIELDS = ('x','vec','row','reset','t','base')


def version():
    files = ('__init__.py prepare.py network.py screen.py weights.json fit.json '
             'stream.mjs stream_check.mjs parity.py stream.test.mjs ')
    return stamp(files+' '.join('dev-'+mode+'.json' for mode in MODES))


def pack(a,dtype):
    return b64encode(np.ascontiguousarray(a,dtype=dtype).tobytes()).decode('ascii')


@contextmanager
def pipe(weights):
    """Run one Node child per validation run. Never copy observations to disk."""
    with subprocess.Popen(['node',str(HERE/'stream_check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as js:
        def exchange(doc):
            js.stdin.write(json.dumps(doc,allow_nan=False,separators=(',',':')).encode('ascii')+b'\n')
            js.stdin.flush()
            line=js.stdout.readline().strip()
            check(line,'Node stopped')
            return line
        try:
            model={k:weights[k] for k in ('strength','model')}
            check(exchange(model)==b'ready','Model not loaded')
            yield exchange
        finally:
            js.stdin.close()
            js.wait(timeout=30)
            check(js.returncode==0,'Stream execution failed')


def synthetic():
    """Include missing fixes, re-entry, floor changes and speed-limited jumps."""
    rng=np.random.default_rng(714278)
    n=437
    lengths=rng.integers(0,11,size=n)
    lengths[:11]=np.arange(11)
    missing=[13,14,69,210,235,236,237,418]
    lengths[missing]=0
    row=np.repeat(np.arange(n),lengths).astype('i4')
    vec=rng.uniform(0.,5.,len(row))*np.exp(1j*rng.uniform(-np.pi,np.pi,len(row)))
    x=rng.uniform(-3.,3.,(len(row),prepare.WIDTH)).astype('f4')
    base=np.c_[np.cumsum(rng.normal(0.,.55,(n,2)),axis=0),np.zeros(n)]
    base[43:,0]+=8.
    base[105:,2]-=1.
    base[160:,2]-=1.
    base[215:,2]+=2.
    base[290:330,:2]=base[289,:2]
    base[missing]=np.nan
    reset=np.r_[True,np.diff(base[:,2])!=0.]
    reset[361]=True
    return dict(t=.5*np.arange(n),reset=reset,row=row,vec=vec,x=x,base=base)


def replay(mode):
    check(mode in MODES,'Development only')
    for _,_,w in prepare.walks(mode,train=False):
        check(not {'truth','mark','marks','same','POSI'}&w.keys(),'Unexpected label')
        yield {k:w[k] for k in FIELDS}


def compare(w,net,strength,send):
    row=w['row']
    n=len(w['t'])
    m=len(row)
    counts=np.bincount(row,minlength=n)
    live=np.isfinite(w['base']).all(1)
    check(w['t'].shape==(n,) and np.isfinite(w['t']).all()
          and (abs(np.diff(w['t'])-.5)<1e-8).all(),'Half-second clock')
    check(w['x'].dtype==np.float32 and w['x'].shape==(m,prepare.WIDTH)
          and w['vec'].shape==(m,) and np.iscomplexobj(w['vec'])
          and counts.shape==(n,) and counts.max()<=10 and (np.diff(row)>=0).all()
          and w['base'].shape==(n,3) and (live|np.isnan(w['base']).all(1)).all()
          and w['reset'].shape==(n,) and w['reset'].dtype==bool,'Frame mismatch')
    payload=dict(x=pack(w['x'],'<f4'),vec=pack(w['vec'],'<c16'),base=pack(w['base'],'<f8'),
                 reset=pack(w['reset'],'u1'),counts=pack(counts,'u1'))
    decoded=np.frombuffer(b64decode(send(payload),validate=True),dtype='<f8')
    check(len(decoded)==n*12+m,'Wrong response length')
    rows=decoded[:n*12].reshape(n,12)
    shift,(_,prob)=network.forward(net,w)
    keep=1.-np.bincount(row,weights=prob,minlength=n)
    delta=dict(shift=abs(shift-(rows[:,0]+1j*rows[:,1])),
               keep=abs(keep-rows[:,2]),prob=abs(prob-decoded[n*12:]))
    stats=Counter(walks=1,ticks=n,candidates=m,empty=int((counts==0).sum()),
                  resets=int(w['reset'].sum()),missing=int((~live).sum()))
    previous=network.unpack(w)
    for j,(name,factor,memory) in enumerate((('selected',strength,True),('full',1.,True),
                                              ('direct',1.,False))):
        base=network.display(w,previous,shift,factor,memory)
        js=rows[:,3+3*j:6+3*j]
        check((np.isfinite(js).all(1)|np.isnan(js).all(1)).all(),'Partial fix')
        joint=np.isfinite(js).all(1)&live
        stats[name+'_missing_diff']=int((np.isfinite(js).all(1)!=live).sum())
        stats[name+'_floor_diff']=int((js[joint,2]!=base[joint,2]).sum())
        delta[name]=np.linalg.norm(js[joint,:2]-base[joint,:2],axis=1)
    peak={}
    for k,v in delta.items():
        check(np.isfinite(v).all(),'Nonfinite error')
        peak[k]=float(v.max(initial=0.))
        stats[k+'_nonzero']=int(np.count_nonzero(v))
        stats[k+'_diff']=int((v>ATOL[k]).sum())
    return stats,peak


def run(rows,doc,send):
    net={k:np.asarray(v,dtype='f8') for k,v in doc['model'].items()}
    counts=Counter()
    maximum={k:0. for k in ATOL}
    for i,w in enumerate(rows,1):
        c,peak=compare(w,net,doc['strength'],send)
        counts.update(c)
        for k,v in peak.items():
            maximum[k]=max(maximum[k],v)
        if i%20==0:
            print(i,counts['ticks'],flush=True)
    return dict(counts=dict(counts),max_abs=maximum)


def verify(report):
    check(report['source']==version() and report['tolerance']==ATOL and
          report['strength'] in FACTORS and report['strength']==read('weights')['strength']
          and set(report['cases'])==set(MODES)|{'synthetic'},'Unexpected implementation')
    for mode,data in report['cases'].items():
        counts=data['counts']
        if mode=='synthetic':
            check((counts['walks'],counts['ticks'],counts['missing'])==(1,437,8),'Synthetic input')
        else:
            ref=read('dev-'+mode)['total']
            check((counts['walks'],counts['ticks'])==(63,56533)
                  and all(counts[k]==ref[k] for k in ('walks','ticks','candidates')),
                  'Development inputs')
        check(set(data['max_abs'])==set(ATOL) and all(
            0.<=v<=ATOL[k] for k,v in data['max_abs'].items()),'Numerical tolerance')
        for field in ATOL:
            possible=counts['candidates'] if field=='prob' else counts['ticks']
            check(counts[field+'_diff']==0 and 0<=counts[field+'_nonzero']<=possible
                  and bool(counts[field+'_nonzero'])==bool(data['max_abs'][field]),
                  'Forecast mismatch')
        for arm in ('selected','full','direct'):
            check(counts[arm+'_floor_diff']==counts[arm+'_missing_diff']==0,'Validity mismatch')


def main():
    src=version()
    doc=read('weights')
    check(read('fit')['source']['weights.json']==src['weights.json'],'Unregistered network')
    cases={}
    with pipe(doc) as send:
        for mode in ('synthetic',*MODES):
            rows=[synthetic()] if mode=='synthetic' else replay(mode)
            print('comparing',mode,flush=True)
            cases[mode]=run(rows,doc,send)
            print(mode,cases[mode]['max_abs'],flush=True)
    report=dict(source=src,tolerance=ATOL,strength=doc['strength'],cases=cases)
    verify(report)
    save('parity',report)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
