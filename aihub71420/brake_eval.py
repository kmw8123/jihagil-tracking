"""Check a second display controller including motion over longer intervals."""
from collections import Counter
import json
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .advantage_eval import pm,read,ROOT,HERE,hashfile,MODEL,ARMS,source,load,score_walk,summary,smoothness
from .advantage import decide,render
from .glide import glide
from .braking import brake


def motion(w,p):
    s=p[:,0]+1j*p[:,1]
    v=np.diff(s)
    c=smoothness(w,p)
    q=s[4:]-s[:-4]
    a,b=q[:-4],q[4:]
    ok=(abs(a)>1.)&(abs(b)>1.)
    reversal=((a*b.conjugate()).real<-.5*abs(a)*abs(b))&ok
    c.update(distance=float(abs(v).sum()),imu=float(abs(w['active'][1:]).sum()),
             pairs_2s=int(ok.sum()),reverse_2s=int(reversal.sum()),
             move_then_stop=int(((abs(v[:-1])>.25)&(abs(v[1:])<.05)).sum()))
    return c


def main():
    sig=read('timing')
    record=read('advantage-eval')
    cfg=record['training']
    if cfg['weights']!=hashfile(MODEL) or cfg['source']!=source():
        raise ValueError('Weights changed')
    models=joblib.load(MODEL)
    members=[models[name] for name in ARMS]
    source_names=('brake_eval','braking')
    out={'methods':{name:hashfile(HERE/(name+'.py')) for name in source_names},
         'weights':cfg['weights'],'modes':{}}
    for mode in pm.MODES:
        tables=[]
        totals={k:Counter() for k in ('baseline','balanced','glide','brake')}
        for job in pm.jobs():
            w=load(job,mode,sig)
            z,g=decide(w,members)
            views={'baseline':w['screen'],'balanced':render(w['screen'],z,g),
                   'glide':glide(w,z,g),'brake':brake(w,z,g)}
            if mode!='full':
                np.testing.assert_allclose(views['brake'],w['screen'],atol=1.e-6,rtol=0.)
            for name,p in views.items():
                totals[name].update(motion(w,p))
            tables.append(score_walk(job,pm.load(pm.cache(job,mode)),views))
        scores=summary(tables)
        hands=summary([r for r in tables if r[0][0] in ('2018','2019')])
        for key,c in totals.items():
            if key!='brake' and scores[key]!=record['modes'][mode]['scores'][key]:
                raise ValueError('Replay changed')
            c['distance_ratio']=round(c.pop('distance')/c.pop('imu'),5)
            print(mode,key,scores[key]['pass3'],scores[key]['pass5'],dict(c),flush=True)
        out['modes'][mode]=dict(scores=scores,hand_protocol=hands,motion=totals)
    if any(hashfile(HERE/(name+'.py'))!=v for name,v in out['methods'].items()):
        raise ValueError('Source changed')
    (ROOT/'advantage-brake.json').write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
