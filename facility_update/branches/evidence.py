"""After predictions, check age of registered radio observations without imputation."""
from collections import defaultdict,Counter
import numpy as np
from tracking.train import xy
from .run import HERE,p,sm,HOME
from .radio_guard import receive

def measure(s,f,index):
    w=p.src.view(s,f); t=w['t']
    cache=p.src.CACHE/('sealed-'+s+'-'+f.name)
    p.check(p.sha(cache)==index[cache.name],'Old trajectory changed')
    with np.load(cache,allow_pickle=False) as z:baseline=z['learned_static']
    mapping=sm.load_map(s,w['start'])
    events=sm.observations(f,mapping[2])
    fixes=receive(events,t)
    p.check(fixes==sm.observe(events,t),'Guard changed current outputs')
    p.check(fixes[:len(t)//2]==receive(events,t[:len(t)//2]),'Future observations')
    # Current and previous measurements only. No interpolation between fixes.
    latest=np.maximum.accumulate(np.array([i if q is not None else -1 for i,q in enumerate(fixes)]))
    y=p.src.label(f)
    j=t.searchsorted(y[1:,0],side='right')-1
    target=xy(y[1:],w['start'][1:3])
    counts=defaultdict(Counter)
    for k,g,q in zip(j,target,y[1:],strict=True):
        point=complex(*g)
        h=latest[k]
        lag=np.inf if h<0 else q[0]-t[h]
        state='no_fix' if h<0 else 'fresh' if lag<=2.5 else 'old_10' if lag<=10 else 'older'
        v=baseline[k]
        correct=abs(complex(*v[:2])-point)<=5 and v[2]==q[3]
        r=counts[state]
        r.update(points=1,display=int(correct))
        if h>=0:
            loc,fl,sigma=fixes[h]
            r.update(same=int(fl==q[3]),xy5=int(abs(loc-point)<=5),
                hit5=int(fl==q[3] and abs(loc-point)<=5),strong=int(sigma<=5),
                useful=int(fl==q[3] and abs(loc-point)<=5 and not correct))
    return counts

def run():
    index=p.read(p.src.HERE/'sealed.json')['hashes']
    expect=p.read(p.src.HERE/'report.json')['scores']['learned_static']
    result=defaultdict(lambda:defaultdict(Counter))
    for s,f in p.src.files(p.src.EVAL):
        for k,r in measure(s,f,index).items():
            for g in [s,'all']:result[g][k].update(r)
    for site,counts in result.items():
        p.check(sum(z['points'] for z in counts.values())==expect[site]['points'],'Changed denominator')
        p.check(sum(z['display'] for z in counts.values())==expect[site]['hit5'],'Different control')
    doc=dict(source={n:p.sha(HERE/n) for n in ('evidence.py','radio_guard.py','../../unseen_site/static_map.py')},
        field_verified=False,post_hoc=True,counts={k:dict(v) for k,v in result.items()})
    p.src.save_json(HERE/'age.json',doc)
    for k,v in result.items():print(k,dict(v))
if __name__=='__main__':run()
