"""Prepare training-only comparisons using the same anchor targets in all conditions."""
from collections import Counter
from pathlib import Path
import numpy as np
from corridor_posterior import fit as cf
from . import frames as f,check,stamp,digest,read,save,HERE,LOCAL,SITES


def version():
    return stamp('PLAN.md __init__.py prepare.py frames.py ../corridor_posterior/fit.py '
        '../corridor_posterior/field.py ../survey_mix/survey.py ../survey_mix/survey.json '
        '../history_rank/survey.py ../history_rank/survey.json ../signal_sequence/prepare.py')


def samples(w,d):
    marks=w['mark'][1:]
    t=w['t']
    ix=t.searchsorted(marks[:,0],side='right')-1
    check(ix.min()>=0 and (marks[:,0]-t[ix]<=.501).all(),'Training marker clocks')
    good=f.field.parts(d)[0][ix]&(d['base'][ix,2]==marks[:,3])
    base=abs(f.field.coords(d['base'])[ix]-w['z'][1:])
    stat=Counter(walks=1,marks=len(good),used=int(good.sum()),hit=int(((base<=5.)&good).sum()))
    if not good.any():
        return None,stat
    x,z,ok=[np.concatenate(g) for g in zip(*f.batches(d,ix[good]),strict=True)]
    dist=abs(z-w['z'][1:][good,None])
    stat.update(pairs=int(ok.sum()))
    return (x[ok],dist[ok],base[good],ok.sum(1)),stat


def main():
    src=version()
    survey=cf.survey
    seq=survey.sv.rt.p
    sig,session,route=seq.ready(),survey.ready(),survey.sv.ready()['files']
    LOCAL.mkdir(exist_ok=True,parents=True)
    check(not LOCAL.is_symlink() and not LOCAL.resolve().is_relative_to(HERE.parent),'Unsafe destination')
    counts={}
    hashes={}
    for s in SITES:
        counts[s]={k:Counter() for k in cf.STREAMS}
        batches={k:[] for k in cf.STREAMS}
        for i,w in enumerate(seq.train(s,sig)):
            a=survey.load(s,i,session)
            b=survey.sv.load(s,i,route)
            for k,r,m in [('session',a,'research'),('route',b,'research'),('phone',b,'phone')]:
                block,stat=samples(w,cf.convert(w,r,m))
                counts[s][k].update(stat)
                if block is not None:
                    batches[k].append(block)
        for k,arr in batches.items():
            x,dist,base,n=[np.concatenate(g) for g in zip(*arr,strict=True)]
            file=LOCAL/f'{s}-{k}.npz'
            doc=dict(x=x,dist=dist,base=base,n=n)
            if file.exists():
                with np.load(file,allow_pickle=False) as old:
                    for name,a in doc.items():
                        np.testing.assert_array_equal(a,old[name])
            else:
                np.savez(file,**doc)
            hashes[file.name]=digest(file)
        print(s,dict(counts[s]['session']),flush=True)
    check(src==version() and len(hashes)==15,'Training inputs')
    total={k:sum((a[k] for a in counts.values()),Counter()) for k in cf.STREAMS}
    save('data',dict(source=src,sites=counts,total=total,hashes=hashes))
    print(total)


if __name__=='__main__':
    main()
