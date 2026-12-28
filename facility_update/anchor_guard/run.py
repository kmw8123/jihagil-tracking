"""Lock every one-source omission and both policies before opening validation/development labels."""
from .stream import frames,play,np
from hashlib import sha256
from pathlib import Path
from threadpoolctl import threadpool_limits
from ..interactions import audit as m
from ..interactions.dual import display,widths
from ..motion_fix.validate import verify_prefix

HOME=Path(__file__).resolve().parent
check=m.src.check


def pins():
    return {k:m.p.sha(HOME/k) for k in ('PLAN.md','run.py','stream.py','grade.py',
            '../interactions/replay_seal.json','../motion_fix/validation.json',
            '../interactions/coverage.py','../interactions/dual.py')}


def digest(rows):
    h=sha256()
    for _,t,items in rows:
        h.update(t.tobytes())
        for key,(path,audit,trials) in items.items():
            h.update(key.encode());h.update(path.tobytes());h.update(repr(audit).encode())
            for i,kind,alt in trials:
                h.update((str(i)+kind).encode());h.update(alt.tobytes())
    return h.hexdigest()


def early_repeat(out,sub):
    path,log,trials=out
    first,short,part=sub
    n=len(first)
    np.testing.assert_array_equal(path[:n],first)
    check(log[:n]==short,'Acceptance prefix')
    expected=[row for row in trials if row[0]<n]
    for (i,k,x),(j,l,y) in zip(expected,part,strict=True):
        check((i,k)==(j,l),'Omitted event prefix')
        np.testing.assert_array_equal(x[:len(y)],y)


def simulate(config,tree,slope,split,name):
    dev=split==m.src.EVAL
    source=pins()
    lock=m.p.read(m.HERE/'replay_seal.json')
    check(all(m.p.sha(m.HERE/k)==v for k,v in lock['source'].items()),'Code drift')
    if dev:
        geometry,maps=m.p.geometry()
        check(maps==m.p.read(m.p.HERE/'locked.json')['public_maps'],'Different maps')
    data=[]
    old=sha256()
    max_delta=0.
    for site,f in m.src.files(split):
        w=m.src.view(site,f)
        t=w['t']
        initial=w['start'][3]
        raw=m.model.predict(w,*config)
        g=m.gps(f)
        msg=m.packet(tree,g,t,w['start'],raw)
        half,n=verify_prefix(tree,g,t,w['start'],raw,msg)
        if dev:
            chart=m.sm.load_map(site,w['start'])
            events=m.sm.observations(f,chart[2])
            obs=m.receive(events,t)
            sub=m.receive([r for r in events if r[0]<=t[n-1]],t[:n])
            anchors=m.p.registered(geometry[site],chart[1],False)
            x,_=m.recover(t,w['p'],w['start'],raw,obs,anchors)
            prefix,_=m.recover(t[:n],w['p'][:n+1],w['start'],raw[:n],sub,anchors)
            np.testing.assert_array_equal(prefix,x[:n])
            levels=set(chart[0])
        else:
            check(site=='2019','Unexpected validation')
            x=raw;levels={0,1,2};obs=[None]*len(t);sub=obs[:n];anchors={}
        ok=np.isfinite(w['p'])&(w['p']>0)
        def branch(k):
            y,_,ev=m.combine(t,x,w['start'],levels,slope,msg,k,obs,anchors,ok)
            return y,ev
        free=branch('off')
        full=branch('learned_20')
        both=display(x,free,full,slope,widths(msg))
        for arr in (free[0],full[0],both['first'],both['distance']):old.update(arr.tobytes())
        ref=both['distance'] if dev else full[0]
        inputs=frames(t,x,levels,slope,msg,obs,anchors,ok)
        short=frames(t[:n],x[:n],levels,slope,half,sub,anchors,ok[:n+1])
        items={}
        for key,guard in [('base',False),('guard',True)]:
            path,log,trials=play(initial,inputs,guard)
            if key=='base':
                np.testing.assert_allclose(path,ref,rtol=0,atol=1.e-8,equal_nan=True)
                max_delta=max(max_delta,float(np.nanmax(abs(path-ref))))
                flags=np.array([[k in q for k in ('gps','radio','stairs')] for q,_ in log])
                np.testing.assert_array_equal(flags,free[1]|full[1])
            np.testing.assert_array_equal(path[:,2],ref[:,2])
            if not dev:check(all(k=='gps' for _,k,_ in trials),'Non-GPS validation')
            items[key]=(path,log,trials)
            early_repeat(items[key],play(initial,short,guard))
        data.append((f,t,items))
        print(name,len(data),flush=True)
    check(len(data)==9 and source==pins(),'Changed split or code')
    if dev:check(old.hexdigest()==lock['prediction'],'Baseline changed')
    seal=dict(source=source,development=dev,predictions=digest(data),walks=len(data),prefixes=2*len(data),
              control=old.hexdigest(),max_vs_original_m=max_delta)
    target=HOME/(name+'_lock.json')
    m.src.save_json(target,seal)
    check(m.p.read(target)==seal and digest(data)==seal['predictions'],'Prediction mismatch')
    from .grade import report
    result=report(data,dev)
    result['seal']=m.p.sha(target)
    m.src.save_json(HOME/(name+'.json'),result)
    for arm in ('base','guard'):
        print(name,arm,result[arm]['metrics'],result[arm]['episodes'],flush=True)


def main():
    check(m.src.TRAIN=={'2018':22,'2022':89,'2025':72} and m.src.VAL=={'2019':9} and
          m.src.EVAL=={'CAR':3,'UJITI':2,'UJIUB':4},'Unexpected split')
    config,tree,slope=m.net()
    simulate(config,tree,slope,m.src.VAL,'validation')
    simulate(config,tree,slope,m.src.EVAL,'development')


if __name__=='__main__':
    with threadpool_limits(1):main()
