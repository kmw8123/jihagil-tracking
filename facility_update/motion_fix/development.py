"""Development comparison. No re-selection on CAR, UJITI or UJIUB."""
from collections import Counter,defaultdict
from hashlib import sha256
import numpy as np
from .train import HERE,HOME,pins,sha,gps,model,src
from .validate import net,verify_prefix,read,quality,selection,score,stats
from .fusion import packet,combine
from ..ipin import predict as p
from ..radio import recover
from ..lifespan import trace
from ..branches.radio_guard import receive
from unseen_site import static_map as sm

MODES=['off','phone','learned','radio','radio_fix','facility','facility_fix']

def run_arm(w,raw,chart,info,slope,pack,profile):
    t=w['t']
    obs,stairs=info
    corrected,_=recover(t,w['p'],w['start'],raw,obs,stairs)
    outputs={};diagnostics={}
    ok=np.isfinite(w['p'])&(w['p']>0)
    for name in MODES:
        use=name.startswith(('radio','facility'))
        lift=name.startswith('facility')
        cfg=profile if name=='learned' or name.endswith('_fix') else (
              profile.replace('learned','reported') if name=='phone' else 'off')
        x,n,events=combine(t,corrected if use else raw,w['start'],chart[0],slope,
           pack,cfg,obs if use else None,stairs if lift else None,ok)
        outputs[name]=x
        diagnostics[name]=n
    return outputs,diagnostics

def prior(w,raw,chart,obs,stairs,spread):
    fixed,_=recover(w['t'],w['p'],w['start'],raw,obs,stairs)
    base=sm.locate(w,fixed,chart,obs)
    x,mask=p.locate(w,fixed,chart,obs,stairs)
    return trace(base,x,mask,spread)['fade']

def forecast(site,f,geometry,index,config,tree,slope,profile,spread):
    w=src.view(site,f)
    t=w['t']
    cache=src.CACHE/('sealed-'+site+'-'+f.name)
    src.check(p.sha(cache)==index[cache.name],'Source')
    with np.load(cache,allow_pickle=False) as d:raw=d['learned']
    np.testing.assert_array_equal(model.predict(w,*config),raw)
    fixes=gps(f)
    pack=packet(tree,fixes,t,w['start'],raw)
    chart=sm.load_map(site,w['start'])
    signals=sm.observations(f,chart[2])
    obs=receive(signals,t)
    anchors=p.registered(geometry[site],chart[1],False)
    paths,usage=run_arm(w,raw,chart,(obs,anchors),slope,pack,profile)
    short,m=verify_prefix(tree,fixes,t,w['start'],raw,pack)
    cut={k:(a if k=='start' or a.ndim==0 else a[:m+int(k=='p')]) for k,a in w.items()}
    half,_=run_arm(cut,raw[:m],chart,(receive(signals,t[:m]),anchors),slope,short,profile)
    for k in paths:np.testing.assert_array_equal(half[k],paths[k][:m])
    paths['joint']=prior(w,raw,chart,obs,anchors,spread)
    paths['inertial']=raw
    return t,pack,paths,usage

def changes(a,b):
    left,right=[np.vstack(q) for q in (a,b)]
    hit=lambda r:(r[:,1]==1)&(r[:,0]<=5)
    good=[int(hit(r).sum())-int(hit(q).sum()) for q,r in zip(a,b,strict=True)]
    return dict(gained=int(sum(hit(right)&~hit(left))),lost=int(sum(hit(left)&~hit(right))),
                walks_up=sum(v>0 for v in good),walks_down=sum(v<0 for v in good))

def evaluate(batch):
    metrics=defaultdict(list)
    totals=defaultdict(Counter)
    for t,y,pack,paths,usage in batch:
        for k,x in paths.items():metrics[k].append(score(t,x,y))
        for k,n in usage.items():totals[k].update(n)
    pairs=[('off','learned'),('phone','learned'),('radio','radio_fix'),('radio','facility'),
           ('radio_fix','facility_fix'),('facility','facility_fix'),('joint','facility'),('joint','facility_fix')]
    return dict(quality=quality([(t,y,pack) for t,y,pack,_,_ in batch]),
                scores={k:stats(v) for k,v in metrics.items()},updates=dict(totals),
                compared={a+'_to_'+b:changes(metrics[a],metrics[b]) for a,b in pairs})

def run():
    config,tree,slope=net()
    frozen=read('validation')
    profile=frozen['selected']
    src.check(profile==selection(frozen['table'])=='learned_20','Model lock')
    src.check(pins(read('validation_seal')['source'])==read('validation_seal')['source'],'Source')
    lock=p.read(p.HERE/'locked.json')
    geometry,maps=p.geometry()
    src.check(lock['source']==p.pins() and maps==lock['public_maps'],'Plan')
    index=p.read(src.HERE/'sealed.json')['hashes']
    pri=read('../calibration')['prior']
    spread=np.hypot(pri['angle_rad'],pri['speed_log'])
    control=read('../joint')
    sources=pins(['DEVELOPMENT.md','development.py','validation.json','../joint.json',
                  '../radio.py','../lifespan.py','../branches/radio_guard.py'])
    old,allpred=sha256(),sha256()
    results=[]
    for site,f in src.files(src.EVAL):
        t,pack,paths,usage=forecast(site,f,geometry,index,config,tree,slope,profile,spread)
        for a in paths.values():allpred.update(a.tobytes())
        old.update(paths['joint'].tobytes())
        results.append((site,f,t,pack,paths,usage))
        print('forecast',len(results),flush=True)
    src.check(old.hexdigest()==control['prediction'] and pins(sources)==sources,'Old control')
    src.save_json(HERE/'dev_seal.json',dict(source=sources,prediction=allpred.hexdigest(),
        development=src.EVAL,control=old.hexdigest(),profile=profile,prefixes=len(MODES)*len(results)))
    groups=defaultdict(list)
    for s,f,t,pack,paths,usage in results:
        row=(t,src.label(f),pack,paths,usage)
        for k in (s,'all'):groups[k].append(row)
    report={s:evaluate(rows) for s,rows in groups.items()}
    src.check(report['all']['scores']['joint']==control['scores']['all']['joint'],'Control')
    src.save_json(HERE/'dev.json',dict(source=pins(['dev_seal.json']),development=True,
                                      field_verified=False,group=report))
    for k,v in report.items():print(k,v['quality'],[(a,r['hit5']) for a,r in v['scores'].items()])

if __name__=='__main__':run()
