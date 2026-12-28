from ..pressure_lead.candidate import (HERE as PREV,src,read,sha,check,np,sha256,fit,setup,inputs,
                                        outputs,threadpool_limits)
from ..pressure_lead.run import signatures,digest,journey
from ..decouple.run import pins
from ..decouple.score import evaluate
from .state import display

HOME=PREV.parent/'stable_floor'
D=PREV.parent/'decouple'


def run():
    old=read(PREV/'val_lock.json')
    check(old['source']==signatures(),'Sources')
    keys={k:sha(HOME/k) for k in ('PLAN.md','state.py','run.py','../decouple/development_lock.json',
                                 '../decouple/validation_lock.json')}
    config=setup()
    H=float(config[0]['height'])
    tree,training=fit(H)
    check(training==old['training'],'Training drift')
    for name,split in [('validation',src.VAL),('development',src.EVAL)]:
        locked=read(D/(name+'_lock.json'))
        check(locked['source']==pins(),'Previous input changed')
        baseline=sha256()
        rows=[]
        if name=='development':
            from ..interactions import audit as m
            _,quality,slope=m.net()
            geometry,maps=m.p.geometry()
            check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Maps')
        for site,f in src.files(split):
            w,r=inputs(site,f)
            t=w['t']
            raw=outputs(w,r,tree,config,['strict'])
            fixed=raw['base']
            levels={0,1,2}
            if name=='development':
                chart=m.sm.load_map(site,w['start'])
                obs=m.receive(m.sm.observations(f,chart[2]),t)
                anchors=m.p.registered(geometry[site],chart[1],False)
                msg=m.packet(quality,m.gps(f),t,w['start'],fixed)
                fixed,_=journey(m,w,fixed,chart,obs,anchors,slope,msg,baseline)
                levels=set(chart[0])
            result=display(fixed,raw,w['p'],H,levels)
            for n in (len(t)//4,len(t)//2,3*len(t)//4):
                early=display(fixed[:n],{k:z[:n] for k,z in raw.items()},w['p'][:n+1],H,levels)
                for k in result:np.testing.assert_array_equal(early[k],result[k][:n])
            if not len(r):np.testing.assert_array_equal(result['stable'],fixed)
            rows.append((f,t,result))
        if name=='development':
            check(baseline.hexdigest()==locked['prior']['baseline'],'Development drift')
        seal=dict(source=keys,prediction=digest(rows),prefixes=3*len(rows))
        src.save_json(HOME/(name+'_lock.json'),seal)
        check(seal==read(HOME/(name+'_lock.json')) and seal['prediction']==digest(rows),'Seal')
        table=evaluate([(t,x,src.label(f)) for f,t,x in rows])
        oldtable=read(D/(name+'.json'))['scores']
        for k in ('base','guarded'):check(table[k]==oldtable[k],'Different baseline')
        a=table['base']
        b=table['stable']
        ok=all(b['metrics'][k]>=a['metrics'][k] for k in ('floor','hit3','hit5'))
        ok=ok and b['dynamics']['all_tick_changes']<=a['dynamics']['all_tick_changes']
        report=dict(scores=table,criterion=ok,independent=False,deploy=False,seal=sha(HOME/(name+'_lock.json')))
        src.save_json(HOME/(name+'.json'),report)
        print(name,ok,b,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
