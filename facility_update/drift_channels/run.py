"""One preregistered candidate. Original training reproduced in memory."""
from ..motion_uncertainty.learn import proposal, fit
from .stream import check_arm
from ..anchor_guard.run import (HOME as PRIOR,m,play,frames,digest,early_repeat,verify_prefix,
                                 check,np,pins as oldpins,threadpool_limits)
from pathlib import Path

HERE=Path(__file__).resolve().parent


def pins():
    return {k:m.p.sha(HERE/k) for k in ('PLAN.md','stream.py','../motion_uncertainty/learn.py','../motion_uncertainty/run.py','run.py','grade.py',
            '../anchor_guard/validation_lock.json','../anchor_guard/development_lock.json',
            '../anchor_guard/validation.json','../anchor_guard/development.json')}


def compare(config,tree,slope,group,name,training,fitted):
    dev=group==m.src.EVAL
    lock=m.p.read(PRIOR/(name+'_lock.json'))
    check(oldpins()==lock['source'],'Prior code mismatch')
    if dev:
        geometry,maps=m.p.geometry()
        check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Different maps')
        check(m.p.read(HERE/'validation.json')['seal']==m.p.sha(HERE/'validation_lock.json'),'Validation missing')
    original=[];data=[];sites=[];controls=[]
    source=pins()
    for site,f in m.src.files(group):
        w=m.src.view(site,f)
        t=w['t']
        start=w['start'][3]
        raw=m.model.predict(w,*config)
        g=m.gps(f)
        msg=m.packet(tree,g,t,w['start'],raw)
        half,n=verify_prefix(tree,g,t,w['start'],raw,msg)
        if dev:
            plan=m.sm.load_map(site,w['start'])
            signals=m.sm.observations(f,plan[2])
            obs=m.receive(signals,t)
            sub=m.receive([q for q in signals if q[0]<=t[n-1]],t[:n])
            anchors=m.p.registered(geometry[site],plan[1],False)
            x,_=m.recover(t,w['p'],w['start'],raw,obs,anchors)
            prefix,_=m.recover(t[:n],w['p'][:n+1],w['start'],raw[:n],sub,anchors)
            np.testing.assert_array_equal(prefix,x[:n])
            levels=set(plan[0])
        else:
            check(site=='2019','Bad validation split')
            levels={0,1,2};x=raw;obs=[None]*len(t);anchors={};sub=obs[:n]
        ok=np.isfinite(w['p'])&(w['p']>0)
        context=frames(t,x,levels,slope,msg,obs,anchors,ok)
        prefix=frames(t[:n],x[:n],levels,slope,half,sub,anchors,ok[:n+1])
        old={k:play(start,context,flag) for k,flag in [('base',False),('guard',True)]}
        original.append((f,t,old))
        previous=old['guard']
        items={'guard':previous}
        alternative=proposal(start,context,fitted)
        early_repeat(alternative,proposal(start,prefix,fitted))
        np.testing.assert_array_equal(alternative[0][:,2],previous[0][:,2])
        items['adaptive']=alternative
        controls.append((f,t,items))
        arms=check_arm(start,context,fitted)
        small=check_arm(start,prefix,fitted)
        for k in arms:
            early_repeat(arms[k],small[k])
            np.testing.assert_array_equal(arms[k][0][:,2],previous[0][:,2])
        np.testing.assert_array_equal(arms['fixed'][0],previous[0])
        np.testing.assert_array_equal(arms['adaptive'][0],alternative[0])
        data.append((f,t,arms))
        sites.append(site)
        print(name,len(data),flush=True)
    check(len(data)==9 and digest(original)==lock['predictions'],'Prior predictions changed')
    prev=m.p.read(HERE.parent/'motion_uncertainty'/(name+'_lock.json'))
    check(digest(controls)==prev['proposed'] and training==prev['training'],'Learned control mismatch')
    check(source==pins(),'Code changed')
    seal=dict(source=source,previous=lock['predictions'],proposed=digest(data),prefixes=6*len(data),training=training)
    target=HERE/(name+'_lock.json')
    m.src.save_json(target,seal)
    check(seal==m.p.read(target) and digest(data)==seal['proposed'],'Unlocked')
    from .grade import evaluate
    report=evaluate(sites,data,name)
    report['seal']=m.p.sha(target)
    m.src.save_json(HERE/(name+'.json'),report)
    print(name,report['overall'],flush=True)


def main():
    check(m.src.TRAIN=={'2018':22,'2022':89,'2025':72} and m.src.VAL=={'2019':9} and
          m.src.EVAL=={'CAR':3,'UJITI':2,'UJIUB':4},'Unexpected split')
    cfg=m.net()
    fitted,training=fit(cfg[0])
    print(training,flush=True)
    compare(*cfg,m.src.VAL,'validation',training,fitted)
    compare(*cfg,m.src.EVAL,'development',training,fitted)


if __name__=='__main__':
    with threadpool_limits(1):main()
