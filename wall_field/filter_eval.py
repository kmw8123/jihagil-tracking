"""Compare heading filters on the same streams as the independent-window diagnostic."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from slot_signal.orbit import centers,turn
from heading_rescue.gap import bridge
from turn_arrival.evaluate import measure
from . import control as c,train,atlas,particles,radio,bearing


def hold(s,arc,pts,p):
    f=s[:,2]
    path=np.c_[np.zeros((len(f),2)),f]
    z,ok,start=centers(path,np.zeros_like(arc),pts,p)
    delta=turn(arc,z,ok,start)
    target,ready,_=centers(path,delta,pts,p)
    return bearing.show(complex(*s[0,:2]),f,bridge(target,ready,delta,arc,start))


def source():
    return dict(atlas=atlas.version(),control=c.source(),radio=radio.signature(),
        **{n:c.hashfile(c.HERE/(n+'.py')) for n in ('particles','bearing','filter_eval')})


def main():
    ctrl,maps=train.check()
    obs=c.load('radio')
    src=source()
    if obs['source']!=src['radio']:
        raise ValueError('Radio source mismatch')
    old=json.loads((c.HERE/'heading.json').read_text('utf8'))
    settings=('forced','natural')
    rows={k:[] for k in settings}
    stats={k:{} for k in settings}
    changed={k:{} for k in settings}
    affected={k:[] for k in settings}
    year=None
    checks=0
    for i,job in enumerate(c.pm.jobs()):
        if job[0]!=year:
            year=job[0]
            layers=atlas.load(year,4,maps)
        w=c.inputs(job,ctrl['files'])
        s=w['fast']
        r=c.verified(radio.path(job),obs['files'])
        a=dict(baseline=hold(s,r['arc'],r['pts'],r['p']))
        b=dict(baseline=s)
        origin=complex(*s[0,:2])
        for tag,atlas_map in [('bank',{}),('drawing',layers)]:
            result=particles.propose(origin,s[:,2],r,atlas_map)
            a[tag]=particles.render(s,result,None)
            b[tag]=particles.render(s,result,r['absent'])
            n=min(100,len(s)//2)
            check=particles.propose(origin,s[:n,2],{k:x if k=='pts' else x[:n] for k,x in r.items()},atlas_map)
            for left,right in zip(result,check,strict=True):
                np.testing.assert_allclose(left[:n],right,rtol=0,atol=1.e-7)
            checks+=1
        for k,views in zip(settings,(a,b),strict=True):
            measure(dict(screen=views['baseline'],active=r['arc']),views,stats[k],changed[k])
            entry=c.ctl.score_walk(job,w,views)
            rows[k].append(entry)
            if r['absent'].any():
                affected[k].append(entry)
        if i%10==0:
            print('walks',i+1,flush=True)
    out=dict(source=src,checks=checks)
    for key in settings:
        z=c.ctl.summary(rows[key])
        missing=c.ctl.summary(affected[key])
        if z['baseline']!=old[key]['scores']['baseline']:
            raise ValueError('Ablation drift')
        for tag,t in z.items():
            if t['floor_count']!=z['baseline']['floor_count'] or t['references']!=691 or t['missing']:
                raise ValueError('Changed floors')
            m=stats[key][tag]
            m['ratio']=round(m.pop('distance')/m.pop('imu'),6)
            print(key,tag,t['pass3'],t['pass5'],missing[tag]['pass5'],m['reverse'])
        out[key]=dict(scores=z,affected=missing,motion=stats[key])
    if source()!=src or checks!=126:
        raise ValueError('Inputs changed')
    (c.HERE/'particles.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
