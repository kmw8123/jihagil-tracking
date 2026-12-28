"""Post-hoc arithmetic on the exact same frozen predictions. No model choice."""
from .candidate import (HERE,src,read,sha,check,np,sha256,fit,setup,inputs,outputs,threadpool_limits)
from .run import digest,journey,signatures
from unseen_site.metrics import score


def audit(rows):
    out={}
    for name,g in [('all',np.ones(len(rows),bool)),('first',rows[:,4]>0),('ordinary',rows[:,4]==0)]:
        v=rows[g]
        a,b=v[:,0]<=5,v[:,2]<=5
        f,h=v[:,1]>0,v[:,3]>0
        win=b&h&~(a&f)
        lost=a&f&~(b&h)
        out[name]=dict(points=len(v),base=int(sum(a&f)),floor_only_swap=int(sum(a&h)),
                    horizontal_only_swap=int(sum(b&f)),full=int(sum(b&h)),wins=int(sum(win)),losses=int(sum(lost)),
                    lost_xy=int(sum(lost&h)),lost_floor=int(sum(lost&b)),lost_both=int(sum(lost&~b&~h)),
                    gain_xy=int(sum(win&f)),gain_floor=int(sum(win&a)),gain_both=int(sum(win&~a&~f)))
    return out


def main():
    from ..interactions import audit as m
    val=read(HERE/'val_lock.json')
    dev=read(HERE/'dev_lock.json')
    select=read(HERE/'selection.json')
    check(signatures()==val['source'] and sha(HERE/'selection.json')==dev['decision'],'Source changed')
    config=setup()
    tree,train=fit(float(config[0]['height']))
    check(train==val['training'],'Different trees')
    pick=select['challenger']
    old=sha256()
    _,quality,slope=m.net()
    geometry,maps=m.p.geometry()
    check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Maps changed')
    rows=[]
    for site,f in src.files(src.EVAL):
        w,r=inputs(site,f)
        t=w['t']
        raw=outputs(w,r,tree,config,[pick])
        msg=m.packet(quality,m.gps(f),t,w['start'],raw['base'])
        chart=m.sm.load_map(site,w['start'])
        events=m.sm.observations(f,chart[2])
        obs=m.receive(events,t)
        anchors=m.p.registered(geometry[site],chart[1],False)
        combo={k:journey(m,w,x,chart,obs,anchors,slope,msg,old if k=='base' else None)[0]
               for k,x in raw.items()}
        rows.append((f,t,raw,combo))
    check(old.hexdigest()==dev['baseline'] and digest(rows)==dev['predicted'] and
        digest([(f,t,c) for f,t,_,c in rows])==dev['coupled'],'Prediction changed')
    parts=[]
    for f,t,_,d in rows:
        y=src.label(f)
        a=score(t,d['base'],y)
        b=score(t,d[pick],y)
        parts.append(np.c_[a[:,:2],b[:,:2],a[:,2]])
    result=audit(np.vstack(parts))
    check(result['all']['wins']==15 and result['all']['losses']==36,'Delta changed')
    src.save_json(HERE/'factorial.json',dict(same_predictions=True,post_hoc=True,
                  signatures={k:sha(HERE/k) for k in ('dev_lock.json','factorial.py','DIAGNOSIS.md')},
                  scores=result))
    print(result)


if __name__=='__main__':
    with threadpool_limits(1):main()
