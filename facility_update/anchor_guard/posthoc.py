"""One-tick release diagnostics. Only after the accepted-policy runs were sealed."""
from .run import m,frames,play,pins,digest,HOME,sha256,check,threadpool_limits,np
from .stream import Pair
from .grade import hit,count_one
from tracking.train import xy
from collections import Counter,defaultdict


def relax_once(start,context,reference,log):
    runner=Pair(start,True)
    windows=[]
    for i,c in enumerate(context):
        prev=runner.clone() if log[i][1] else None
        value,used,blocked=runner.advance(c)
        if blocked:
            assert blocked==log[i][1]
            prev.guard=False
            alternate,_,_=prev.advance(c)
            prev.guard=True
            window=[alternate]+[prev.advance(frame)[0] for frame in context[i+1:i+61]]
            windows.append((i,'+'.join(blocked),np.array(window)))
    return windows


def run():
    seal=m.p.read(HOME/'development_lock.json')
    check(pins()==seal['source'],'Prior source')
    config,tree,slope=m.net()
    geo,maps=m.p.geometry()
    check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Map changed')
    records=[]
    metadata=[]
    h=sha256()
    for site,f in m.src.files(m.src.EVAL):
        w=m.src.view(site,f)
        t=w['t']
        raw=m.model.predict(w,*config)
        msg=m.packet(tree,m.gps(f),t,w['start'],raw)
        d=m.sm.load_map(site,w['start'])
        obs=m.receive(m.sm.observations(f,d[2]),t)
        anchors=m.p.registered(geo[site],d[1],False)
        x,_=m.recover(t,w['p'],w['start'],raw,obs,anchors)
        context=frames(t,x,set(d[0]),slope,msg,obs,anchors,np.isfinite(w['p'])&(w['p']>0))
        data={key:play(w['start'][3],context,flag) for key,flag in [('base',False),('guard',True)]}
        trials=relax_once(w['start'][3],context,*data['guard'][:2])
        for i,k,window in trials:
            h.update((str(i)+k).encode());h.update(window.tobytes())
        records.append((f,t,data))
        metadata.append((site,trials))
    check(digest(records)==seal['predictions'],'Changed display')
    m.src.save_json(HOME/'posthoc_lock.json',dict(original=seal['predictions'],release=h.hexdigest(),
        source={k:m.p.sha(HOME/k) for k in ('POSTHOC.md','posthoc.py','development.json')}))
    groups=defaultdict(Counter)
    source=defaultdict(lambda:defaultdict(Counter))
    for (f,t,data),(site,windows) in zip(records,metadata,strict=True):
        y=m.src.label(f)
        a,b=[m.score(t,rows[0],y) for rows in data.values()]
        before,after=hit(a),hit(b)
        gain=~before&after
        loss=before&~after
        last_fail=np.r_[False,(~before&~after)[:-1]]
        last_pass=np.r_[False,(before&after)[:-1]]
        for key in ('all',site):
            c=groups[key]
            c.update(points=len(a),base=int(sum(before)),guard=int(sum(after)),
                     gained=int(sum(gain)),lost=int(sum(loss)),blocked_ticks=len(windows),
                     better_1m=int(sum(a[:,0]-b[:,0]>1)),worse_1m=int(sum(b[:,0]-a[:,0]>1)),
                     prior_both_failed=int(sum(last_fail)),next_hit_base=int(sum(last_fail&before)),
                     next_hit_guard=int(sum(last_fail&after)),prior_both_hit=int(sum(last_pass)),
                     kept_base=int(sum(last_pass&before)),kept_guard=int(sum(last_pass&after)))
        z=xy(y[1:],y[0,1:3])
        stamps=y[1:,0]
        for i,kind,window in windows:
            for tag,lo,hi in [('first',0.,10.),('later',10.,30.)]:
                c=source[tag][kind]
                c['total']+=1
                k=int(stamps.searchsorted(t[i]+lo,side='right' if lo else 'left'))
                if k>=len(z) or stamps[k]-t[i]>hi:
                    c['missing_checkpoint']+=1
                    continue
                j=int(t.searchsorted(stamps[k],side='right'))-1
                row=window[j-i]
                seen=stamps[k]-t[j]<=.501 and np.isfinite(row).all()
                alt=(np.linalg.norm(z[k]-row[:2]),row[2]==y[k+1,3]) if seen else (np.inf,0)
                count_one(c,b[k],alt,None)
    doc=dict(buildings=dict(groups),guard_effect={k:dict(v) for k,v in source.items()},
             post_hoc=True,seal=m.p.sha(HOME/'posthoc_lock.json'))
    m.src.save_json(HOME/'posthoc.json',doc)
    print(doc)


if __name__=='__main__':
    with threadpool_limits(1):run()
