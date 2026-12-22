"""Replay 135 half-second input streams and compare all outputs to batch research."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import online,motion,evaluate,infer,site17
from .train import HERE,code,p,dump,jsonfile


def version():
    return motion.version()|code('motion.json','STREAM.md','online.py','online_check.py')


def replay(mode,s,v,r):
    obj=online.Tracker(mode)
    out=s.copy()
    used=np.zeros(len(s),bool)
    finite=np.isfinite(s).all(1)
    for i,x in enumerate(s):
        query=tuple(zip(r['z'][i//2],r['score'][i//2])) if i%2==0 else ()
        position,floor=(complex(*x[:2]),float(x[2])) if finite[i] else (None,None)
        z=obj.update(position,floor,v[i],query)
        if len(obj.moves)>7 or len(obj.grid)>13 or ((z is not None)!=finite[i]):
            raise ValueError('Invalid online history or availability')
        if z is not None:
            out[i,:2]=z.real,z.imag
        used[i]=obj.used
    return out,used


def check(mode,files,reference):
    peak=0.
    key=online.POLICY[mode]
    rows=[]
    stats=Counter()
    walks=0
    for site in (site17.SITES if mode=='external' else p.YEARS):
        count=len(site17.codes(site,'validation')) if mode=='external' else infer.rec.N[site]
        for i in range(count):
            w=infer.get(site,i,mode,files)
            s,v=w['s'],w['v']
            r={k:w[k] for k in ('z','score','strength')}
            out,mask=replay(mode,s,v,r)
            views,used=motion.choose(s,v,r,mode)
            dist=np.linalg.norm(out[:,:2]-views[key][:,:2],axis=1)
            peak=max(peak,float(np.nanmax(dist)))
            if peak>1.e-5 or not np.array_equal(mask,used[key]):
                raise ValueError(('Different causal display',mode,site,i,peak,int(np.nanargmax(dist)),
                                  int((mask!=used[key]).sum())))
            stats.update(evaluate.motion(s,out))
            stats.update(requests=int(mask.sum()))
            y=evaluate.truth(site,i)
            rows.append(evaluate.evaluate(w['t'],out,y,w['origin']))
            walks+=1
    scores=evaluate.tables(np.vstack(rows))
    if stats!=reference['motion'][key] or scores!=reference['scores'][key] or walks!=reference['walks']:
        raise ValueError('Metrics changed in online replay')
    print(mode,key,walks,peak,stats['ticks'],scores['pass5'],flush=True)
    return dict(variant=key,walks=walks,peak_m=peak,motion=stats,scores=scores)


def main():
    sig=version()
    files=infer.frozen()
    ref=jsonfile(HERE/'motion.json')['modes']
    result={mode:check(mode,files,ref[mode]) for mode in infer.MODES}
    if sig!=version() or files!=infer.frozen():
        raise ValueError('Rebuild comparisons')
    dump(HERE/'online.json',dict(source=sig,modes=result))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
