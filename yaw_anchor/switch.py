"""Check what would be displayed during a real simultaneous heading/magnetic outage."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from floor_atlas import conditional as prev
from route_transfer import evaluate as ev
from signal_match.score import seq,undirected
from . import freeze,pose,evaluate as score,check,stamp,save,read,sensors,MODES

ARMS=('previous','rotation_only','replace','blend')
MAP={'none':'gps','sparse':'sparse','full':'combined','research':'combined'}


def version():
    return score.version()|stamp('scores.json switch.py SWITCH.md ../floor_atlas/conditional.py '
           '../floor_atlas/conditional.json ../attitude_gap/data.py')


def missing(t,heading,field):
    # No use of a future return to switch early. At start the original tracker owns the screen.
    check(len(t)>0 and np.all(np.diff(t)>0),'Missing time grid')
    return ((np.arange(len(t))>=11)&(np.searchsorted(heading,t,side='right')==0)
            &(np.searchsorted(field,t,side='right')==0))


def detect(s,i,t):
    a,b,c,_=sensors.paths((s,'validation',i))
    with np.load(a if s=='2018' else b,allow_pickle=False) as f, np.load(c,allow_pickle=False) as m:
        h=f['AHRS' if s=='2018' else 'a'][:,0]
        magnetic=m['MAGN'][:,0]
    return missing(t,h,magnetic)


def handoff(base,path,active,mode,arm):
    if arm=='previous' or not active.any():
        return base
    check(arm in ARMS and mode in MAP,'Handoff')
    key=MAP[mode]
    current=base[:,0]+1j*base[:,1]
    target=path[key+('_turn' if arm=='rotation_only' else '_joint')][:len(base)]
    proposal=target.copy()
    if arm=='blend':
        c=path[key+'_confidence'][:len(base)]
        # Keep the incumbent if ambiguity remains. Restrict change to 8m.
        step=target-current
        gain=.5*np.clip((c-.45)/.45,0.,1.)
        proposal=current+gain*step/np.maximum(1.,abs(step)/8.)
    candidate=np.where(active,proposal,current)
    z=pose.cap(candidate,current[0])
    return np.c_[z.real,z.imag,base[:,2]]


def prepare():
    check(read('../floor_atlas/conditional')['source']==prev.version(),'Previous code')
    streamed,_=prev.prepare()
    data=freeze.all_paths()
    result={}
    counts=Counter()
    for (s,i),(w,path) in data.items():
        t=w['t']
        active=detect(s,i,t)
        n=len(t)//2
        np.testing.assert_array_equal(detect(s,i,t[:n]),active[:n])
        counts.update(walks=1,ticks=len(t),affected=int(active.any()),active=int(active.sum()),cuts=1)
        for name in MODES:
            old,origin,pressure,cases=streamed[name][s,i]
            np.testing.assert_allclose(t,old,atol=1.e-7,rtol=0.)
            np.testing.assert_allclose(origin,w['origin'],atol=1.e-7,rtol=0.)
            base=cases['location']
            outputs={}
            for k in ARMS:
                s1=handoff(base,path,active,name,k)
                np.testing.assert_allclose(s1[:n],handoff(base[:n],path,active[:n],name,k),atol=1.e-9,rtol=0.)
                np.testing.assert_array_equal(s1[:,2],base[:,2])
                if not active.any():
                    np.testing.assert_array_equal(s1,base)
                outputs[k]=s1
            result.setdefault(name,{})[s,i]=t,origin,outputs,bool(w['natural'])
    return result,counts


def evaluate(d):
    groups={}
    motion={k:Counter() for k in ARMS}
    pairs={k:{} for k in ARMS}
    for (s,i),(t,origin,outputs,natural) in d.items():
        y=ev.truth(s,i)
        key=s,undirected(seq(y))
        multi=np.any(np.diff(y[:,3]))
        for k,path in outputs.items():
            e=ev.evaluate(t,path,y,origin)
            step=np.diff(path[:,:2],axis=0)
            a=step[1:]
            b=step[:-1]
            fast=np.linalg.norm(step,axis=1)
            flips=((np.sum(a*b,axis=1)<-.5*fast[1:]*fast[:-1])&(fast[1:]>.1)&(fast[:-1]>.1))
            motion[k].update(ticks=len(t),over3mps=int((fast>1.50001).sum()),reversals=int(flips.sum()))
            hit=int(((e[:,1]==1)&(e[:,0]<=5.)).sum())
            if k=='previous':
                target=hit
            pairs[k].setdefault(key,np.zeros(2,int))[:]+=[len(e),hit-target]
            for g in ('all','absent' if natural else 'observed','multi' if multi else 'single'):
                groups.setdefault(g,{}).setdefault(k,[]).append(e)
    grades={g:{k:dict(score.scores(a),**score.paired(b['previous'],a)) for k,a in b.items()}
            for g,b in groups.items()}
    return dict(groups=grades,displays=motion,paired={k:prev.interval(r) for k,r in pairs.items()})


def main():
    src=version()
    paths,counts=prepare()
    comparison={}
    for mode,d in paths.items():
        v=evaluate(d)
        comparison[mode]=v
        print(mode,[(k,a['pass5'],a['pass3'],v['groups']['absent'][k]['pass5'],
              a['gained'],a['lost'],v['displays'][k]['reversals']) for k,a in v['groups']['all'].items()])
    check(src==version(),'Changed inputs')
    save('switch',dict(source=src,controls=counts,scores=comparison))
    print(dict(counts),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
