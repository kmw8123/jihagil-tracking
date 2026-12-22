"""Use the existing instantaneous landmark regressor to veto proposed path corrections."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from wall_field import reversal
from signal_sequence import control,predict,evaluate as e
from . import evaluate,diagnose,features,collect as c
from .collect import p


def version():
    return dict(model=evaluate.version(),external=predict.version(),reversal=p.hashfile(Path(reversal.__file__)),
        **{k:p.hashfile(c.HERE/(k+'.py')) for k in ('check','diagnose')})


def support(point,reference):
    return (np.exp(-.5*(abs(reference['z']-point[:,None])/3.)**2)*reference['score']*reference['valid']).max(1)


def solve(s,v,r,values,other):
    a=features.expand(s,v,r,values['score'])
    k=np.arange(len(v))
    gain=np.where(a['valid'],values['gain'][k//2],-2.)
    j=gain.argmax(1)
    q=a['score'][k,j]
    top=a['score'].argmax(1)
    target=a['z'][k,j]
    offset=abs(target-features.xy(s))
    general=(a['valid'][k,j]&(gain[k,j]>=.18)&(q>=.42)&(offset>=1.)&(offset<=20.)&(k%2==0))
    strict=general&(gain[k,j]>=.4)&(q>=.60)
    old=support(features.xy(s),other)
    vote=support(target,other)
    veto=(old>=.50)&(old>vote+.07)
    use=strict&~veto
    positive=general&(vote>=.45)&(vote>old+.10)
    def move(mask):
        return control.follow(s,v,target,mask,blend=.8,limit=12.,hold=4)
    chosen=move(use)
    views=dict(baseline=s,strict=move(strict),veto=chosen,confirm=move(positive),
               filtered=reversal.variants(chosen,v)['selective'],smooth=reversal.variants(s,v)['selective'])
    return a,views,dict(first=a['z'][k,top],peak=a['score'][k,top],goal=target,conf=q,trust=use,
                        strict=strict,positive=positive,veto=strict&veto)


def main():
    src=version()
    meta=predict.ready()
    manifest=c.ready()
    values=diagnose.output()
    counts={m:Counter() for m in p.c.MODES}
    def run(job,m,s,v):
        r=c.load(job,m,manifest)
        pred=diagnose.load(job,m,values)
        old=e.stream(meta,job,m)
        a,views,d=solve(s,v,r,pred,old)
        n=len(s)//2
        short=lambda q,k:{key:z[:k] for key,z in q.items()}
        j=(n+1)//2
        b,t,g=solve(s[:n],v[:n],short(r,j),short(pred,j),short(old,n))
        e.prefix(views,d,t,g,n)
        e.prefix(a,{},b,{},n)
        for screen in views.values():
            if np.max(abs(np.diff(features.xy(screen))))>1.50001:
                raise ValueError('Speed violation')
        counts[m].update({name:int(d[name].sum()) for name in ('strict','positive','veto','trust')})
        return a,views,d
    out=e.replay(run,src)
    out.update(counts=counts,weights=meta['weights'])
    primary=json.loads((c.HERE/'metrics.json').read_text('utf8'))
    for m,item in out['modes'].items():
        if item['scores']['strict']!=primary['modes'][m]['scores']['strict']:
            raise ValueError('Different control')
    if out['checks']!=252 or src!=version():
        raise ValueError('Incomplete replay')
    (c.HERE/'checks.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
