"""Retrospective reachability if the independent pre-radio position were a candidate."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import HERE, SITES, MODES, source, read, check, digest
from .audit import aligned, motion_file, unpack, sv, est


def compare(h,mode,k,z,floor,prior):
    s,view,points,q=(h[mode+'_'+key] for key in ('s','view','z','q'))
    good,begin=est.segments(s,view,h['v'])
    option,_,valid=est.evidence(s,view,h['v'],points,q,mode=='research',k)
    old=((abs(option-z[:,None])<=5.)&valid).any(1)
    delta=abs(est.coord(view)[k]-est.coord(prior)[k])
    extra=(np.isfinite(prior[k]).all(1)&(prior[k,2]==view[k,2])&(delta>.25)&(delta<100.)&
           good[k]&(k>begin[k]))
    right=good[k]&(view[k,2]==floor)
    held=right&(abs(est.coord(view)[k]-z)<=5.)
    added=extra&(abs(est.coord(prior)[k]-z)<=5.)
    bad=right&~held
    return Counter(marks=len(k),unchanged=int(held.sum()),eligible=int(right.sum()),
                   supported=int((bad&old).sum()),unreachable=int((bad&~old).sum()),
                   new_options=int((bad&~old&added).sum()),extra_correct=int((bad&added).sum()),
                   would_lose=int((held&extra&~added).sum()))


def main():
    index=sv.ready()['files']
    files=sv.rt.p.ready()
    counts={mode:Counter() for mode in MODES}
    for site in SITES:
        for i,w in enumerate(sv.rt.p.train(site,files)):
            h=sv.load(site,i,index)
            k,_=aligned(h['t'],w['mark'])
            prior,=unpack(motion_file(site,i),'prior')
            for mode in MODES:
                counts[mode].update(compare(h,mode,k,w['z'][1:],w['mark'][1:,3],prior))
    report=dict(source=source()|{'alternative.py':digest(HERE/'alternative.py')},training=counts)
    dest=HERE/'alternative.json'
    if dest.exists():
        check(read('alternative')==report,'Different alternative count')
    else:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')
    print(counts)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
