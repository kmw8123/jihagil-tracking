"""Bounded replay on the first development recording at each site, downstream of fusion."""
from time import perf_counter_ns
import numpy as np
from .validate import HERE,YEARS,MODES,geo,load,atlas,cache,path,mode,verify,checksum
from .live import Live,BUFFER


def stream(d,index,pts,w,prob,expected,n=320):
    n = min(n,len(d['t']))
    state = Live(index,pts,w,d['start'][0],d['ref'].item())
    actual = {k:[] for k in expected}
    elapsed = []
    for i,t in enumerate(d['t'][:n]):
        t1=perf_counter_ns()
        out = state.step(t,d['prior'][i],d['v'][i],prob[i])
        elapsed.append((perf_counter_ns()-t1)/1.e6)
        for k,v in out.items():
            actual[k].append(v)
    result = {}
    for k,ref in expected.items():
        a,b = np.array(actual[k]),ref[:n]
        if not np.array_equal(a[:,2],b[:,2],equal_nan=True):raise ValueError('Mismatching floors')
        if not np.array_equal(np.isnan(a),np.isnan(b)):raise ValueError('Missing state')
        e = np.linalg.norm(a[:,:2]-b[:,:2],axis=1)
        result[k]=dict(over_mm=int((e>.001).sum()),max_mm=round(float(np.nanmax(e))*1000,5))
    return dict(ticks=n,buffer=len(state.items),**result),elapsed


def main():
    out = {}
    elapsed = []
    w = load(HERE/'rank.npz')
    for yr in YEARS:
        job = (yr,'validation',0)
        d = load(path(job))
        data = load(cache(*job))
        index = atlas(geo(yr)[0])
        out[yr] = {}
        for key in MODES:
            r = mode(d,key)
            ref = {k:data[key+'_'+k] for k in ('best','cluster')}
            out[yr][key],timing = stream(r,index,data[key+'_pts'],w,data[key+'_prob'],ref)
            elapsed.extend(timing)
        print(yr,out[yr],flush=True)
    print('ms, p50/95/99/100',np.round(np.percentile(elapsed,[50,95,99,100]),3),flush=True)
    verify(HERE/'stream.json',dict(live=checksum(HERE/'live.py'),check=checksum(HERE/'runtime.py'),
           bound=BUFFER,measurements=len(elapsed),results=out))


if __name__=='__main__':
    main()
