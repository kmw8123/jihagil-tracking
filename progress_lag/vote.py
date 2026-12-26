"""A single fixed comparison for delayed map display. No future sensor input."""
import json
from zipfile import ZipFile
import numpy as np
from graph_walker import follow,beam,display,data,pace,freeze,match,motion
from graph_walker.fetch import ROOT,verify
from pace_transfer import model as mixed
from bearing_axis.walks import read_validation
from . import replay,evaluate,model
from .model import HERE,save,stamp,require

def choose(paths,start,goal,theta,hyp):
    e,u,scale,yaw,cost=hyp
    q=np.arange(min(len(e),16))
    if goal not in q:
        q=np.append(q,goal)
    weight=np.exp(-cost[q]/1.25)
    weight/=weight.sum()
    net=paths.net
    xy=net.start[e[q]]+net.unit[e[q]]*u[q,None]
    centre=np.average(xy,axis=0,weights=weight)
    spread=np.linalg.norm(xy-centre,axis=1)
    if weight@spread<.38:
        return goal
    choices=[paths.move(start,(e[j],u[j]),.75) for j in q]
    ok=np.isfinite([gap for _,gap in choices])
    if not ok.any():
        return goal
    weight[~ok]=0.
    weight/=weight.sum()
    point=np.stack([paths.position(*pose) for pose,_ in choices])
    d=point[:,None]-point[None,:]
    support=np.exp(-(d*d).sum(2)/.32)@weight
    expected=theta+yaw[q]
    change=point-paths.position(*start)
    projection=change[:,0]*np.cos(expected)+change[:,1]*np.sin(expected)
    disagree=1.-projection/np.maximum(.12,np.linalg.norm(change,axis=1))
    rank=np.minimum(4.,spread)+.32*cost[q]-2.*support+.45*disagree
    rank[~ok]=np.inf
    return q[rank.argmin()]

def collect(paths,values,v,truth):
    t,_,h,ok,origin=values
    net=paths.net
    tracker=beam.Beam(net,origin)
    pos=paths.nearest(origin)
    arms={name:dict(pose=pos,linked=True,aim=paths.position(*pos),
                 stats=dict(changes=0,unlinked=0,lagOver5=0,fast=0),
                 output={k:np.full((len(t),2),np.nan) for k in ('prior','proposal','display')})
          for name in ('agree','vote')}
    raw=paths.position(*pos)
    for i in range(len(t)):
        if not ok[i]:continue
        if v[i]>0:
            raw=tracker.take(h[i],v[i]*.25)
            e,u,scale,y,cost=tracker.hyp
            xy=net.start[e]+net.unit[e]*u[:,None]
            goal=np.linalg.norm(xy-raw,axis=1).argmin()
        for key,s in arms.items():
            before=s['pose']
            prev=paths.position(*before)
            if v[i]>0:
                idx=goal
                if np.linalg.norm(prev-raw)>1.:
                    if key=='agree':
                        idx=follow.alternative(paths,before,goal,e,u,cost,'agree')
                    else:
                        idx=choose(paths,before,goal,h[i],tracker.hyp)
                s['aim']=xy[idx]
                s['pose'],gap=paths.move(before,(e[idx],u[idx]),.75)
                s['linked']=bool(np.isfinite(gap))
                if s['linked']:
                    s['stats']['changes']+=int(idx!=goal)
                    s['stats']['lagOver5']+=int(gap>5.)
                else:
                    s['stats']['unlinked']+=1
            s['output']['prior'][i]=raw
            s['output']['proposal'][i]=s['aim']
            if s['linked']:
                p=paths.position(*s['pose'])
                require(np.linalg.norm(p-prev)<=.750001,'speed limit')
                s['output']['display'][i]=p
    scored={}
    for key,s in arms.items():
        pred=(t,s['output']['display'])
        row=match.evaluate(pred,truth)
        row.pop('jump')
        row.update(motion.extra(pred,truth))
        row.update(s['stats'])
        scored[key]=(row,*replay.details(t,s['output'],truth))
    return scored

def acceptable(stat):
    old,new=(stat[k]['display'] for k in ('agree','vote'))
    return bool(new['hit5']>old['hit5'] and
        all(new[k]>=old[k] for k in ('hit3','ends','afterHit')) and
        all(new[k]<=old[k] for k in ('episodes','lostAtEnd')) and
        not any(new[k] for k in ('missing','unlinked','fast')))

def main():
    lock=json.loads((HERE/'freeze.json').read_text('utf8'))
    previous=json.loads((HERE/'metrics.json').read_text('utf8'))
    require(lock['inputs']==model.lock() and previous['frozen']==stamp(HERE/'freeze.json'),'source mismatch')
    joint=mixed.fit([mixed.stack(mixed.graph_rows()),mixed.stack(mixed.optical_rows())])
    digest=freeze.digest(joint)
    require(digest==lock['train']['prior']['joint'],'fit mismatch')
    version={k:stamp(HERE/k) for k in ['metrics.json','vote.py','VOTE.md']}
    save(HERE/'vote-lock.json',dict(model=digest,inputs=version))
    verify(ROOT/'Floor Plans.zip')
    with ZipFile(ROOT/'Floor Plans.zip') as z:
        paths=display.Paths(beam.Network(json.loads(z.read('Floor Plans/FF_p2.json')),data.SCALE[2]))
    rows={k:[] for k in ('agree','vote')}
    for i,(_,v,y) in enumerate(read_validation(),1):
        outputs=collect(paths,v,pace.speed(v,joint),y)
        for k in rows:rows[k].append(outputs[k])
        if i%16==0:print('comparison',i,flush=True)
    metrics={k:replay.summarize(data_) for k,data_ in rows.items()}
    require(metrics['agree']==previous['graph']['joint'],'control comparison')
    result=dict(frozen=stamp(HERE/'vote-lock.json'),comparison=metrics,
           change=evaluate.compare(rows,'agree','vote'),accept=acceptable(metrics),
           reusedDevelopment=True,fieldVerified=False,stationTracks=0,testOpened=False)
    save(HERE/'vote.json',result)
    print(result['change'],metrics['vote']['display'],result['accept'])

if __name__=='__main__':main()
