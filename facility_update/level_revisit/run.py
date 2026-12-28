"""Build a frozen validation and development replay before loading the score labels."""
from ..anchor_guard.run import (HOME as PRIOR,m,play,frames,digest,early_repeat,verify_prefix,
                                 check,np,pins as oldpins,threadpool_limits)
from .learn import HERE,train
from .stream import infer
from hashlib import sha256


def pins():
    return {k:m.p.sha(HERE/k) for k in ('PLAN.md','stream.py','learn.py','run.py','grade.py',
            '../anchor_guard/validation_lock.json','../anchor_guard/development_lock.json',
            '../anchor_guard/validation.json','../anchor_guard/development.json',
            '../radio.py','../../unseen_site/static_map.py','../branches/radio_guard.py')}


def compare(config,tree,slope,trained,group,name):
    model,details=trained
    dev=group==m.src.EVAL
    lock=m.p.read(PRIOR/(name+'_lock.json'))
    check(oldpins()==lock['source'],'Prior code mismatch')
    if dev:
        geometry,maps=m.p.geometry()
        check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Different maps')
        check(m.p.read(HERE/'validation.json')['seal']==m.p.sha(HERE/'validation_lock.json'),'Validation missing')
    original=[];data=[];extra=[]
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
            reg=sorted(set(fl for _,fl in plan[2].values()))
            signals=m.sm.observations(f,plan[2])
            trimmed=[q for q in signals if q[0]<=t[n-1]]
            obs=m.receive(signals,t)
            sub=m.receive(trimmed,t[:n])
            anchors=m.p.registered(geometry[site],plan[1],False)
            x,_=m.recover(t,w['p'],w['start'],raw,obs,anchors)
            prefix,_=m.recover(t[:n],w['p'][:n+1],w['start'],raw[:n],sub,anchors)
            np.testing.assert_array_equal(prefix,x[:n])
            levels=set(plan[0])
        else:
            check(site=='2019','Bad validation split')
            levels={0,1,2};x=raw;obs=[None]*len(t);anchors={};sub=obs[:n]
            signals=trimmed=reg=[];prefix=x[:n]
        ok=np.isfinite(w['p'])&(w['p']>0)
        context=frames(t,x,levels,slope,msg,obs,anchors,ok)
        old={k:play(start,context,flag) for k,flag in [('base',False),('guard',True)]}
        original.append((f,t,old))
        new,tr=infer(t,ok,x,signals,reg,anchors,model)
        subx,subtr=infer(t[:n],ok[:n+1],prefix,trimmed,reg,anchors,model)
        check(subtr==tr[:n],'RF evidence prefix')
        np.testing.assert_array_equal(new[:n],subx)
        np.testing.assert_array_equal(new[:,:2],x[:,:2])
        proposal=play(start,frames(t,new,levels,slope,msg,obs,anchors,ok),True,False)
        early_repeat(proposal,play(start,frames(t[:n],subx,levels,slope,half,sub,anchors,ok[:n+1]),True,False))
        if not dev:np.testing.assert_array_equal(proposal[0],old['guard'][0])
        data.append((f,t,{'guard':old['guard'],'revisit':proposal}))
        extra.append((site,reg,tr))
        print(name,len(data),flush=True)
    check(len(data)==9 and digest(original)==lock['predictions'],'Prior predictions changed')
    check(source==pins(),'Code changed')
    seal=dict(source=source,previous=lock['predictions'],proposed=digest(data),prefixes=len(data),
              evidence=sha256(repr(extra).encode()).hexdigest(),fit=details)
    target=HERE/(name+'_lock.json')
    m.src.save_json(target,seal)
    check(seal==m.p.read(target) and digest(data)==seal['proposed'],'Unlocked')
    from .grade import evaluate
    report=evaluate(data,extra)
    check(report['all']['guard']==m.p.read(PRIOR/(name+'.json'))['guard']['metrics'],'Metrics')
    report['seal']=m.p.sha(target)
    m.src.save_json(HERE/(name+'.json'),report)
    print(name,report['all'],flush=True)


def main():
    check(m.src.TRAIN=={'2018':22,'2022':89,'2025':72} and m.src.VAL=={'2019':9} and
          m.src.EVAL=={'CAR':3,'UJITI':2,'UJIUB':4},'Unexpected split')
    trained=train()
    print('trained',flush=True)
    cfg=m.net()
    compare(*cfg,trained,m.src.VAL,'validation')
    compare(*cfg,trained,m.src.EVAL,'development')


if __name__=='__main__':
    with threadpool_limits(1):main()
