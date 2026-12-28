"""Floor recovery using registered radios and connected plans on a barometer-less phone."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from .ipin import predict as p
from .ipin.score import paired
from unseen_site.metrics import score,stats
from unseen_site import static_map as sm

HOME=Path(__file__).parent
def minimum(anchors,old,new,pos,target):
    if old==new:return abs(target-pos)/3
    sign=1 if new>old else -1
    options=[(pos,0.)]
    for fl in range(old,new,sign):
        left,right=anchors.get(fl,{}),anchors.get(fl+sign,{})
        nexts=[]
        for k in left.keys() & right.keys():
            best=min(t+abs(z-left[k])/3 for z,t in options)
            nexts.append((right[k],best+2.))
        if not nexts:return np.inf
        options=nexts
    return min(t+abs(z-target)/3 for z,t in options)

def recover(t,pressure,start,track,fixes,anchors):
    out=track.copy()
    level=int(start[3])
    anchor=0j
    since=start[0]
    current=None
    switched=0
    baro=np.isfinite(pressure[0]) and pressure[0]>0
    for i,(time,fix) in enumerate(zip(t,fixes,strict=True)):
        if np.isfinite(pressure[i+1]) and pressure[i+1]>0:baro=True
        if baro:continue
        if fix:
            pos,f,sigma=fix
            if sigma<=5. and f in anchors:
                if f==level:
                    anchor=pos;since=time;current=None
                elif current is None or f!=current[0] or time-current[1]>12:
                    current=(f,time)
                elif time-current[1]>=1 and time-since>=minimum(anchors,level,f,anchor,pos):
                    level=f;since=time;anchor=pos;current=None;switched+=1
        if np.isfinite(out[i]).all():out[i,2]=level
    return out,switched

def run():
    names=['radio.py','radio.md','ipin/locked.json','ipin/pixels.json']
    source={k:p.sha(HOME/k) for k in names}
    locked=p.read(p.HERE/'locked.json')
    meta,maps=p.geometry()
    p.check(p.pins()==locked['source'] and locked['public_maps']==maps,'Bad maps')
    index=p.read(p.src.HERE/'sealed.json')['hashes']
    data=[];h=sha256();switches=0
    for site,f in p.src.files(p.src.EVAL):
        w=p.src.view(site,f)
        t=w['t']
        file=p.src.CACHE/('sealed-'+site+'-'+f.name)
        p.check(index[file.name]==p.sha(file),'Source changed')
        with np.load(file,allow_pickle=False) as z:
            np.testing.assert_array_equal(t,z['t'])
            raw=z['learned'];base=z['learned_static']
        d=sm.load_map(site,w['start'])
        observations=sm.observe(sm.observations(f,d[2]),t)
        anchors=p.registered(meta[site],d[1],False)
        fixed,n=recover(t,w['p'],w['start'],raw,observations,anchors)
        mid=len(t)//2
        early,_=recover(t[:mid],w['p'][:mid+1],w['start'],raw[:mid],observations[:mid],anchors)
        np.testing.assert_array_equal(fixed[:mid],early)
        switches+=n
        if n:
            new=sm.locate(w,fixed,d,observations)
            np.testing.assert_array_equal(new[:mid],sm.locate({**w,'phase':w['phase'][:mid]},early,d,observations[:mid]))
        else:
            np.testing.assert_array_equal(raw,fixed)
            new=base
        h.update(new.tobytes())
        data.append((site,f,t,base,new,bool(np.isfinite(w['p']).any())))
    p.check(len(data)==9,'Scope changed')
    report=dict(source=source,events=switches,prediction=h.hexdigest(),field_verified=False,independent=False)
    groups=defaultdict(lambda:[[],[]])
    for site,f,t,base,new,baro in data:
        labels=p.src.label(f)
        vals=[score(t,v,labels) for v in [base,new]]
        for k in ['all',site,site+('_pressure' if baro else '_absent')]:
            for j,q in enumerate(vals):groups[k][j].append(q)
    report['scores']={}
    for k,(a,b) in groups.items():
        old,new=stats(a),stats(b)
        x,y=[np.vstack(q)[:,1]>0 for q in (a,b)]
        report['scores'][k]=dict(base=old,recovery=new,paired=paired(b,a),
                    gained_floor=int((~x&y).sum()),lost_floor=int((x&~y).sum()))
    p.check(report['scores']['all']['base']==p.read(p.src.HERE/'report.json')['scores']['learned_static']['all'],'Different baseline')
    p.check(source=={k:p.sha(HOME/k) for k in names},'Source changed')
    dest=HOME/'radio.json'
    if not dest.exists():p.src.save_json(dest,report)
    else:p.check(p.read(dest)==report,'Replay mismatch')
    print(switches,report['scores']['all'])
if __name__=='__main__':run()
