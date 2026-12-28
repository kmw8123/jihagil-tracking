"""Strict replay plus independent display overlays; single-threaded, no weight files."""
from ..pressure_lead.candidate import (HERE as PRIOR,src,read,sha,check,np,sha256,GATES,fit,
                                       setup,inputs,outputs,threadpool_limits)
from ..pressure_lead.run import signatures,digest,journey
from .display import overlay
from .score import evaluate,eligible

HERE=PRIOR.parent/'decouple'


def pins():
    return {k:sha(HERE/k) for k in ('PLAN.md','display.py','run.py','score.py',
            '../pressure_lead/val_lock.json','../pressure_lead/dev_lock.json',
            '../pressure_lead/selection.json','../pressure_lead/development.json',
            '../interactions/replay_seal.json','../../wall_field/legacy.py')}


def show(w,fixed,strict,raw,levels,H):
    def generate(n):
        return overlay(fixed[:n],raw['base'][:n,2],raw['strict'][:n,2],w['p'][:n+1],H,levels)
    extras=generate(len(fixed))
    for key,v in extras.items():np.testing.assert_array_equal(v[:,:2],fixed[:,:2])
    for n in (len(fixed)//4,len(fixed)//2,3*len(fixed)//4):
        early=generate(n)
        for key in extras:np.testing.assert_array_equal(early[key],extras[key][:n])
    return dict(base=fixed,coupled=strict,**extras)


def freeze(rows,target,prior):
    doc=dict(forecast=digest(rows),source=pins(),walks=len(rows),display_prefix_checks=6*len(rows),prior=prior)
    src.save_json(HERE/(target+'_lock.json'),doc)
    check(doc==read(HERE/(target+'_lock.json')) and digest(rows)==doc['forecast'],'Unlocked displays')


def validation(config,tree,H):
    from wall_field.legacy import PLANS
    levels={i for i in range(3) if f'Floorplan_F0{i}_clean.png' in PLANS['2019'][1]}
    check(len(levels)==3,'Unsupported CNR levels')
    previous=read(PRIOR/'val_lock.json')
    source=[]
    results=[]
    for site,f in src.files(src.VAL):
        w,r=inputs(site,f)
        raw=outputs(w,r,tree,config,GATES)
        source.append((f,w['t'],raw))
        paths=show(w,raw['base'],raw['strict'],raw,levels,H)
        results.append((f,w['t'],paths))
    check(digest(source)==previous['prediction'],'Validation baseline')
    freeze(results,'validation',previous['prediction'])
    table=evaluate([(t,v,src.label(f)) for f,t,v in results])
    prev=read(PRIOR/'selection.json')['scores']
    for k,orig in (('base','base'),('coupled','strict')):
        check(table[k]['metrics']==prev[orig]['metrics'],'Validation mismatched')
    outcome=dict(validation=True,field=False,eligible=eligible(table),scores=table,
                 lock=sha(HERE/'validation_lock.json'))
    src.save_json(HERE/'validation.json',outcome)
    print('Validation',outcome['eligible'],[(k,v['metrics']['floor'],v['metrics']['hit5']) for k,v in table.items()],flush=True)


def development(config,tree,H):
    from ..interactions import audit as m
    from ..motion_fix.validate import verify_prefix
    val=sha(HERE/'validation.json')
    old=read(PRIOR/'dev_lock.json')
    lock=read(m.HERE/'replay_seal.json')
    check(all(m.p.sha(m.HERE/k)==v for k,v in lock['source'].items()),'Interactions changed')
    _,quality,slope=m.net()
    geometry,maps=m.p.geometry()
    check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Map changed')
    sensor=[];paired=[];rows=[]
    baseline=sha256()
    step={'base':0,'strict':0}
    for site,f in src.files(src.EVAL):
        w,r=inputs(site,f)
        t=w['t']
        raw=outputs(w,r,tree,config,['strict'])
        sensor.append((f,t,raw))
        g=m.gps(f)
        msg=m.packet(quality,g,t,w['start'],raw['base'])
        half,n=verify_prefix(quality,g,t,w['start'],raw['base'],msg)
        chart=m.sm.load_map(site,w['start'])
        events=m.sm.observations(f,chart[2])
        obs=m.receive(events,t)
        sub=m.receive([a for a in events if a[0]<=t[n-1]],t[:n])
        anchors=m.p.registered(geometry[site],chart[1],False)
        paths={}
        for k,x in raw.items():
            paths[k],count=journey(m,w,x,chart,obs,anchors,slope,msg,baseline if k=='base' else None)
            step[k]+=count
            early={'t':t[:n],'p':w['p'][:n+1],'start':w['start']}
            head,_=journey(m,early,x[:n],chart,sub,anchors,slope,half,None)
            np.testing.assert_array_equal(head,paths[k][:n])
        paired.append((f,t,paths))
        display=show(w,paths['base'],paths['strict'],raw,set(chart[0]),H)
        if not len(r):
            for v in display.values():np.testing.assert_array_equal(v,paths['base'])
        rows.append((f,t,display))
        print('Replayed',len(rows),flush=True)
    check(old['predicted']==digest(sensor) and old['coupled']==digest(paired)
          and baseline.hexdigest()==lock['prediction']==old['baseline'],'Control prediction drift')
    freeze(rows,'development',dict(baseline=old['baseline'],coupled=old['coupled'],validation=val))
    table=evaluate([(t,v,src.label(f)) for f,t,v in rows])
    prev=read(PRIOR/'development.json')['scores']['interactions']['all']
    for k,orig in (('base','base'),('coupled','strict')):
        check(table[k]['metrics']==prev[orig]['metrics'],'Development mismatch')
    outcome=dict(development=True,independent=False,field=False,validation=val,scores=table,
                 accepted_steps_gps_off=dict(base=step['base'],coupled=step['strict'],
                                             split=step['base'],guarded=step['base']),
                 lock=sha(HERE/'development_lock.json'))
    src.save_json(HERE/'development.json',outcome)
    print('Development',[(k,v['metrics']['floor'],v['metrics']['hit5']) for k,v in table.items()],flush=True)


def main():
    check(src.TRAIN=={'2018':22,'2022':89,'2025':72} and src.VAL=={'2019':9} and
          src.EVAL=={'CAR':3,'UJITI':2,'UJIUB':4},'Unexpected split')
    previous=read(PRIOR/'val_lock.json')
    check(previous['source']==signatures(),'Legacy source')
    config=setup()
    H=float(config[0]['height'])
    tree,training=fit(H)
    check(training==previous['training'],'Changed model')
    validation(config,tree,H)
    development(config,tree,H)


if __name__=='__main__':
    with threadpool_limits(1):main()
