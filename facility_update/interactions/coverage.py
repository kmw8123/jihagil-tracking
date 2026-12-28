"""Same-walk source removal, marker-level direction and recovery diagnostics."""
from collections import Counter,defaultdict
from itertools import product
from .audit import (HERE,net,read,src,sha256,p,sm,receive,recover,gps,
    model,packet,combine,score,stats,np)
from .dual import display,widths

def episodes(good):
    lost=False
    first=False
    failures=back=0
    for hit in good:
        if not lost and not hit:
            failures+=1
            lost=True
        if lost:
            if first and hit:
                back+=1
                lost=False
            first=bool(hit) and lost
    return Counter(loss=failures,recovered=back,open_failure=failures-back)

def dynamics(t,path,y,metrics):
    idx=t.searchsorted(y[1:,0],side='right')-1
    f=path[idx,2].copy()
    f[~np.isfinite(metrics[:,0])]=np.nan
    d=np.sign(np.diff(f,prepend=y[0,3]))
    ref=np.sign(np.diff(y[:,3]))
    counts=episodes((metrics[:,0]<=5)&(metrics[:,1]==1))
    for k,v in zip(ref,d,strict=True):
        a='flat' if k==0 else ('up' if k>0 else 'down')
        b=('missing' if not np.isfinite(v) else 'correct' if k==v else
           'changed' if not k else 'held' if not v else 'reversed')
        counts[a+'_'+b]+=1
    return counts

def key(r,g,s):
    return ('radio' if r else 'local')+('_gps' if g else '')+('_stairs' if s else '')

def compare():
    config,tree,slope=net()
    geometry,maps=p.geometry()
    src.check(maps==p.read(p.HERE/'locked.json')['public_maps'],'Maps')
    names=['COVERAGE.md','coverage.py','replay.json','replay_seal.json','../motion_fix/dev.json']
    pins=lambda:{k:p.sha(HERE/k) for k in names}
    source=pins()
    lock=p.read(HERE/'replay_seal.json')
    for k,d in lock['source'].items():src.check(d==p.sha(HERE/k),'Source changed')
    digest=sha256();control=sha256();batch=[]
    for site,f in src.files(src.EVAL):
        w=src.view(site,f)
        t=w['t']
        raw=model.predict(w,*config)
        chart=sm.load_map(site,w['start'])
        obs=receive(sm.observations(f,chart[2]),t)
        anchors=p.registered(geometry[site],chart[1],False)
        g=gps(f)
        ok=np.isfinite(w['p'])&(w['p']>0)
        state=('pressure' if ok.any() else 'absent')+('_gyro' if w['hasgyro'] else '_no_gyro')
        empty=packet(tree,g[:0],t,w['start'],raw)
        msg=packet(tree,g,t,w['start'],raw)
        results={}
        for r,s in product([False,True],repeat=2):
            signals=obs if r else [None]*len(t)
            x,_=recover(t,w['p'],w['start'],raw,signals,anchors)
            if not r:np.testing.assert_array_equal(x,raw)
            def stream(q):
                value,n,ev=combine(t,x,w['start'],chart[0],slope,q,'learned_20',
                                     signals,anchors if s else None,ok)
                if q is empty:src.check(not n['gnss'],'GNSS leak')
                if not r:src.check(not n['radio'],'Radio leak')
                if not s:src.check(not n['stairs'],'Map leak')
                return value,ev
            free=stream(empty)
            full=stream(msg)
            both=display(x,free,full,slope,widths(msg))
            if r and s:
                for value in (free[0],full[0],both['first'],both['distance']):
                    control.update(value.tobytes())
            results[key(r,False,s)]=free[0]
            results[key(r,True,s)]=both['distance']
        for value in results.values():digest.update(value.tobytes())
        batch.append((state,f,t,results))
    src.check(pins()==source and control.hexdigest()==lock['prediction'],'Full replay drift')
    src.save_json(HERE/'coverage_seal.json',dict(source=source,prediction=digest.hexdigest(),control=control.hexdigest()))
    rows=defaultdict(lambda:defaultdict(list))
    for state,f,t,results in batch:
        y=src.label(f)
        for k,path in results.items():
            m=score(t,path,y)
            d=dynamics(t,path,y,m)
            for a in ('all',state):rows[a][k].append((m,d))
    summary={a:{k:dict(scores=stats([r for r,_ in parts]),events=dict(sum([d for _,d in parts],Counter())))
               for k,parts in group.items()} for a,group in rows.items()}
    main=summary['all']
    baseline=read('dev')['group']['all']['scores']
    for a,b in [('local','off'),('radio','radio'),('radio_stairs','facility'),('local_gps','learned')]:
        src.check(main[a]['scores']==baseline[b],'Mismatch '+a)
    src.check(main['radio_gps_stairs']['scores']==p.read(HERE/'replay.json')['group']['all']['scores']['distance'],'Change')
    src.save_json(HERE/'coverage.json',dict(development=True,field_verified=False,posthoc=True,
                  source=p.sha(HERE/'coverage_seal.json'),group=summary))
    for a,group in summary.items():
        print(a,[(k,v['scores']['hit3'],v['scores']['hit5']) for k,v in group.items()])
        print(group['radio_gps_stairs'])

if __name__=='__main__':compare()
