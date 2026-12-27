"""Existing development routes only. Forecast first, score the sampled display later."""
from collections import Counter
import numpy as np
from graph_walker.dev import previous
from graph_walker import pace
from map_filter import evaluate as mf
from map_filter.evaluate import require,save,stamp,read
from .fit import train,version
from .pace import HERE,load
from .policy import POLICIES,records,predictions,replay,H


def forecast(paths,values,v,model):
    frames,base,x=records(paths,values,v)
    scores=predictions(frames,x,model)
    return {name:replay(paths,frames,base,scores,values[2],v,name) for name in POLICIES}


def checked(paths,obs,model,speed_model):
    values=pace.prepare(obs)
    t=values[0]
    v=pace.speed(values,speed_model)
    out=forecast(paths,values,v,model)
    # Rerun the complete sensor pipeline using only the prefix. Include one
    # extra time sample to avoid truncating an incomplete acquisition interval.
    n=len(t)//2
    partial=type(obs)(obs.origin,obs.heading,
                   {k:q[q[:,0]<=t[n]] for k,q in obs.sensors.items()})
    cut=pace.prepare(partial)
    m=len(cut[0])
    require(0<m<len(t),'Prefix time')
    for i in range(4):
        np.testing.assert_allclose(cut[i],values[i][:m],atol=1.e-8,rtol=0.)
    speed=pace.speed(cut,speed_model)
    np.testing.assert_array_equal(speed,v[:m])
    short=forecast(paths,cut,speed,model)
    for mode in out:
        for i in (0,1):
            np.testing.assert_array_equal(short[mode][i],out[mode][i][:m])
    return t,out


def measure(t,out,y,groups):
    result={}
    for mode,(trace,active,stats) in out.items():
        arg=dict(trace=trace,sumESS=0,refreshes=0,fast=stats['fast'],missingFrames=stats['missingFrames'])
        r,d,c=mf.assess(t,arg,y)
        r.update(stats)
        result[mode]=r,d,c
    j=previous(t,y.time[y.use])
    norm=result['base'][1]
    for mode,(trace,active,stats) in out.items():
        dist=result[mode][1]
        local=groups[mode]
        for i,k in enumerate(j):
            changed=k>=0 and bool(active[max(0,k-H+1):k+1].any())
            group=local['recent' if changed else 'other']
            group.update(marks=1,displayDifference=int(k>=0 and
                   np.linalg.norm(out['base'][0][k]-trace[k])>1.e-5))
            for m in (3,5):
                good=bool(dist[i]<=m)
                before=bool(norm[i]<=m)
                group.update({'gain'+str(m):int(good and not before),
                              'lost'+str(m):int(before and not good),
                              'kept'+str(m):int(before and good),
                              'neither'+str(m):int(not before and not good)})
    return result


def eligible(s,b):
    return mf.passes(s,b) and s['disconnected']==0


def run():
    model=train()
    speed_model=load(5)
    paths,_,walks=mf.validation()
    rows={p:[] for p in POLICIES}
    groups={p:{k:Counter(marks=0,displayDifference=0) for k in ('recent','other')} for p in POLICIES}
    for i,(obs,y) in enumerate(walks,1):
        t,out=checked(paths,obs,model,speed_model)
        results=measure(t,out,y,groups)
        for p,item in results.items():
            rows[p].append(item)
        if i%8==0:
            print(i,'development walks',flush=True)
    stats={k:mf.summarize(v,rows['base']) for k,v in rows.items()}
    control=stats['base']['display']
    ref=read(HERE/'../corridor_consensus/rank.json')['arms']['base']['display']
    for k in ('marks','trips','frames','hit3','hit5','after','afterHit','episodes','recovered',
              'ends','endErrorCm','missing','endMissing','missingFrames','fast','reached95'):
        require(control[k]==ref[k],'Control '+k)
    for p,row in stats.items():
        s=row['display']
        del s['meanESS'],s['refreshes']
        if not groups[p]['recent']['marks']:
            groups[p]['recent'].update({'gain3':0,'gain5':0,'lost3':0,'lost5':0})
        for m in ('3','5'):
            a=sum(z['gain'+m] for z in groups[p].values())
            b=sum(z['lost'+m] for z in groups[p].values())
            require(a-b==s['hit'+m]-control['hit'+m],'Paired delta')
            require(row['paired'][m]==dict(gained=a,lost=b),'Paired counts')
        require(s['marks']==sum(z['marks'] for z in groups[p].values())==1034,'Denominator')
        print(p,*(s[k] for k in ('starts','affected','hit3','hit5','ends','episodes','recovered')))
    require(read(HERE/'lock.json')['version']==version(),'Unstable source')
    report=dict(lock=stamp(HERE/'lock.json'),arms=stats,changes=groups,reusedDevelopment=True,
        testOpened=False,fieldVerified=False,adopted=False,passed=eligible(stats['four']['display'],control))
    save(HERE/'report.json',report)
    print('Passed',report['passed'])


if __name__=='__main__':
    run()
