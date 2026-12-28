"""Train once in memory, select on 2019, replay 2017, lock before every score."""
from .candidate import (HERE,src,read,sha,check,np,sha256,GATES,fit,setup,inputs,outputs,threadpool_limits)
from .metrics import summary,choose


def signatures():
    return {k:sha(HERE/k) for k in ('PLAN.md','candidate.py','metrics.py','run.py',
            '../../unseen_site/model.py','../../unseen_site/fit.json','../../unseen_site/source.py',
            '../../tracking/motion.py','../velocity/learn.py','../interactions/replay_seal.json',
            '../interactions/dual.py','../motion_fix/fusion.py')}


def digest(rows):
    h=sha256()
    for _,t,paths,*_ in rows:
        h.update(t.tobytes())
        for k,a in paths.items():
            h.update(k.encode())
            h.update(a.tobytes())
    return h.hexdigest()


def select(tree,config,training):
    rows=[]
    for site,f in src.files(src.VAL):
        w,r=inputs(site,f)
        paths=outputs(w,r,tree,config,GATES)
        rows.append((f,w['t'],paths))
    seal=dict(training=training,validation=src.VAL,prediction=digest(rows),
              prefixes=len(rows)*len(GATES),source=signatures())
    src.save_json(HERE/'val_lock.json',seal)
    check(read(HERE/'val_lock.json')==seal and digest(rows)==seal['prediction'],'Validation changed')
    scores=summary([(t,a,src.label(f)) for f,t,a in rows])
    prior=read(src.HERE/'fit.json')
    check(scores['base']['metrics']==prior['validation'][prior['selected']],'Validation drift')
    chosen,challenger=choose(scores)
    decision=dict(val_lock=sha(HERE/'val_lock.json'),scores=scores,chosen=chosen,challenger=challenger)
    src.save_json(HERE/'selection.json',decision)
    print('Validation',chosen,challenger,[(k,s['metrics']['floor'],s['dynamics']['first_floor']) for k,s in scores.items()],flush=True)
    return decision


def journey(m,w,x,chart,obs,anchors,slope,msg,old):
    from ..interactions.dual import widths,display
    t=w['t']
    current,_=m.recover(t,w['p'],w['start'],x,obs,anchors)
    ok=np.isfinite(w['p'])&(w['p']>0)
    def stream(profile):
        out,_,ev=m.combine(t,current,w['start'],chart[0],slope,msg,profile,obs,anchors,ok)
        return out,ev
    free=stream('off')
    full=stream('learned_20')
    mixed=display(current,free,full,slope,widths(msg))
    if old is not None:
        for a in (free[0],full[0],mixed['first'],mixed['distance']):old.update(a.tobytes())
    return mixed['distance'],int(free[1][:,2].sum())


def development(tree,config,decision):
    check(read(HERE/'selection.json')==decision,'Unfrozen selection')
    from ..interactions import audit as m
    from ..motion_fix.validate import verify_prefix
    pick=decision['challenger']
    lock=read(m.HERE/'replay_seal.json')
    check(all(m.p.sha(m.HERE/k)==v for k,v in lock['source'].items()),'Interactions changed')
    registered,quality,slope=m.net()
    check(config[1]==registered[1],'Direction model changed')
    geometry,maps=m.p.geometry()
    check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Map changed')
    index=read(src.HERE/'sealed.json')['hashes']
    track_hash=sha256()
    rows=[]
    for site,f in src.files(src.EVAL):
        w,r=inputs(site,f)
        t=w['t']
        paths=outputs(w,r,tree,config,[pick])
        file=src.CACHE/('sealed-'+site+'-'+f.name)
        check(sha(file)==index[file.name],'Mismatch sensor baseline key')
        with np.load(file,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['learned'],paths['base'])
        g=m.gps(f)
        msg=m.packet(quality,g,t,w['start'],paths['base'])
        half,n=verify_prefix(quality,g,t,w['start'],paths['base'],msg)
        chart=m.sm.load_map(site,w['start'])
        events=m.sm.observations(f,chart[2])
        obs=m.receive(events,t)
        sub=m.receive([a for a in events if a[0]<=t[n-1]],t[:n])
        anchors=m.p.registered(geometry[site],chart[1],False)
        pairs={};steps={}
        for k,x in paths.items():
            pairs[k],steps[k]=journey(m,w,x,chart,obs,anchors,slope,msg,
                                track_hash if k=='base' else None)
            early={**w,'t':t[:n],'p':w['p'][:n+1]}
            cropped,_=journey(m,early,x[:n],chart,sub,anchors,slope,half,None)
            np.testing.assert_array_equal(cropped,pairs[k][:n])
        if not len(r):np.testing.assert_array_equal(pairs['base'],pairs[pick])
        rows.append((f,t,paths,pairs,steps,bool(len(r))))
        print('Development replay',len(rows),flush=True)
    check(track_hash.hexdigest()==lock['prediction'],'Interactions trajectory mismatch')
    def pins():
        return dict(predicted=digest(rows),coupled=digest([(f,t,q) for f,t,_,q,*_ in rows]),
                    prefixes=len(rows)*3,baseline=track_hash.hexdigest(),decision=sha(HERE/'selection.json'))
    seal=pins()
    src.save_json(HERE/'dev_lock.json',seal)
    check(read(HERE/'dev_lock.json')==pins(),'Development predictions changed')
    data=[(t,a,b,src.label(f),pressure) for f,t,a,b,_,pressure in rows]
    scores={}
    for name,index in [('sensor',1),('interactions',2)]:
        groups={}
        for key,present in [('all',None),('pressure',True),('absent',False)]:
            groups[key]=summary([(row[0],row[index],row[3]) for row in data
                                 if present is None or row[-1]==present])
        scores[name]=groups
    check(scores['sensor']['all']['base']['metrics']==read(src.HERE/'report.json')['scores']['learned']['all'],
          'Unexpected raw baseline')
    check(scores['interactions']['all']['base']['metrics']==read(m.HERE/'replay.json')['group']['all']['scores']['distance'],
          'Unexpected interactions baseline')
    check(signatures()==read(HERE/'val_lock.json')['source'],'Source drift')
    report=dict(development=True,field_verified=False,independent=False,challenger=pick,
                selected=decision['chosen'],scores=scores,dev_lock=sha(HERE/'dev_lock.json'),
                accepted_stair_observations_no_gps={k:sum(q[k] for _,_,_,_,q,_ in rows) for k in ('base',pick)})
    src.save_json(HERE/'development.json',report)
    return report


def main():
    check(src.TRAIN=={'2018':22,'2022':89,'2025':72} and src.VAL=={'2019':9} and
          src.EVAL=={'CAR':3,'UJITI':2,'UJIUB':4},'Unexpected split')
    config=setup()
    tree,training=fit(float(config[0]['height']))
    print(training,flush=True)
    decision=select(tree,config,training)
    report=development(tree,config,decision)
    for k,v in report['scores'].items():
        print(k,[(a,s['metrics']['floor'],s['dynamics']['first_floor'],s['metrics']['hit5']) for a,s in v['all'].items()])


if __name__=='__main__':
    with threadpool_limits(1):main()
