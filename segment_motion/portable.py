"""Reconcile the local real-sensor development inputs with the JS code over anonymous pipes."""
import json,subprocess
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import evaluation as ev,fit,network as net,stamp,save,check,read,HERE


def version(mode):
    return read('results-'+mode)['source']|stamp('portable.py stream.mjs network.mjs mobile_check.mjs '
                                                 'results-'+mode+'.json')


def messages(a,view):
    s,v,z,q=a['s'],a['v'],a['z'],a['score']
    out=[]
    for i in range(len(view)):
        y,x=None,None
        if np.isfinite(s[i]).all() and np.isfinite(view[i]).all():
            x,y=s[i].tolist(),view[i].tolist()
        elif np.isfinite(s[i]).all()!=np.isfinite(view[i]).all():
            raise ValueError('Missing point')
        step=[float(v[i].real),float(v[i].imag)] if np.isfinite(v[i]) else None
        if i%2:
            out.append([x,y,step,None,None])
        else:
            good=np.isfinite(z[i//2])&np.isfinite(q[i//2])&(q[i//2]>0)
            zz=np.where(good,z[i//2],0j)
            proposals=np.column_stack([zz.real,zz.imag]).tolist()
            out.append([x,y,step,proposals,np.where(good,q[i//2],0.).tolist()])
    return out


def transact(proc,request):
    proc.stdin.write(json.dumps(request,separators=(',',':'),allow_nan=False)+'\n')
    proc.stdin.flush()
    s=proc.stdout.readline()
    if not s:
        raise RuntimeError('Node verification terminated')
    return json.loads(s)


def validate(mode,weights,strength,proc):
    cfg='phone' if mode=='phone' else 'research'
    counts=Counter()
    error,peak,hidden=0.,0,0.
    records=[]
    for s,i,a,view,_,origin in ev.inputs(mode):
        output,_,frame=ev.predict(a,view,weights,cfg=='research',strength[cfg],len(view))
        expected=output['selected']
        ix=np.arange(0,len(view),32)
        x=frame[0][ix]
        python=net.forward(weights,x)[-1]
        mobile=np.asarray(transact(proc,dict(test=x.tolist())),dtype=float)
        np.testing.assert_allclose(mobile,python,rtol=0,atol=1.e-8)
        hidden=max(hidden,float(np.max(abs(mobile-python))))
        resp=transact(proc,dict(mode=cfg,rows=messages(a,view)))
        peak=max(peak,int(resp['max']))
        got=np.array([q if q is not None else [np.nan]*3 for q in resp['view']])
        np.testing.assert_allclose(got,expected,equal_nan=True,rtol=0.,atol=1.e-6)
        error=max(error,float(np.nanmax(abs(got-expected))))
        counts.update(ticks=len(view),walks=1,missing=int((~np.isfinite(got).all(1)).sum()),network_inputs=len(ix))
        records.append((s,i,a['t'],origin,got,expected))
    check(peak<=33,'Unbounded history')
    metrics=[]
    for s,i,t,origin,got,expected in records:
        y=ev.ev.truth(s,i)
        obs=ev.ev.evaluate(t,got,y,origin)
        ref=ev.ev.evaluate(t,expected,y,origin)
        np.testing.assert_array_equal(obs[:,1:],ref[:,1:])
        for r in (3.,5.):
            np.testing.assert_array_equal(ev.ev.success(obs,r),ev.ev.success(ref,r))
        metrics.append(obs)
    scores=ev.ev.tables(np.vstack(metrics))
    check(scores==read('results-'+mode)['scores']['selected'],'Changed mobile result')
    return dict(counts=counts,peak=peak,network_abs=hidden,xy_abs=error,pass3=scores['pass3'],pass5=scores['pass5'])


def main(mode):
    src=version(mode)
    check(stamp(' '.join(src))==src,'Changed code')
    weights,strength=fit.load()
    with subprocess.Popen(['node',str(HERE/'mobile_check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True,encoding='utf8') as proc:
        try:
            data=validate(mode,weights,strength,proc)
        finally:
            proc.stdin.close()
        check(proc.wait(timeout=10)==0,'Check failed')
    check(version(mode)==src and stamp(' '.join(src))==src,'Source changed')
    print(mode,data,flush=True)
    save('mobile-'+mode,dict(source=src,mode=mode,**data))


if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        for item in sys.argv[1:]:
            check(item in ev.MODES,'Unexpected mode')
            main(item)
