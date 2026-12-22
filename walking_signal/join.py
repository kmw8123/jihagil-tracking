"""Factorial comparisons for GPS and held-out path following. Development data only."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from fix_trust.validate import dest
from motion_bank.validate import cache,path,mode,load,grade,success
from .fit import HERE,ROOT,YEARS,VAL,verify,checksum
from .validate import predfile,asset,score,package,local,display,lock
from .smooth import recent,powered


def variants(job,key):
    normal=load(path(job))
    off=load(cache(*job,kind='modes'))
    adjusted=load(dest(job))
    data=load(cache(*job))
    pred=load(predfile(job))
    pts=asset(job[0],key)[1]
    p=pred[key]
    if key=='combined':
        np.testing.assert_array_equal(pts,asset(job[0],'static')[1])
        average=(p+pred['static'])*.5
    paths={}
    for name,state in [('normal',normal),('off',off),('learned',adjusted)]:
        d=mode(state,key)
        old=local(d,data[key+'_pts'],data[key+'_prob'])
        paths['prior' if name=='normal' else name+'_anchor']=display(d,old,False)
        q=local(d,pts,p)
        paths[name]=display(d,q,False)
        paths[name+'_walk']=display(d,q,True)
        paths[name+'_recent']=display(d,recent(d,q),True)
        if name=='learned':
            for tag,prob in [('power',powered(p))]+([('average',average),
                        ('consensus',powered(average))] if key=='combined' else []):
                z=local(d,pts,prob)
                paths[tag+'_walk']=display(d,z,True)
                paths[tag+'_recent']=display(d,recent(d,z),True)
    return score(job,normal,paths)


def paired(rows):
    # Resample whole route groups and all of their repetitions, never single ticks.
    groups={}
    for (year,route,data,*_),*_ in rows:
        key=year,route
        if key not in groups:groups[key]={k:[] for k in data}
        for k,d in data.items():groups[key][k].append(success(d))
    cols=list(rows[0][0][2])
    counts=np.array([[np.concatenate(row[k]).sum() for k in cols] for row in groups.values()])
    n=np.array([len(np.concatenate(row['prior'])) for row in groups.values()])
    r=np.random.default_rng(190077).integers(len(n),size=(5000,len(n)))
    result={}
    for k,col in zip(cols,counts.T):
        change=col-counts[:,cols.index('prior')]
        lo,hi=np.percentile(change[r].sum(1)*100/n[r].sum(1),[2.5,97.5])
        result[k]=dict(improved=int((change>0).sum()),lost=int((change<0).sum()),
                       unchanged=int((change==0).sum()),delta=int(change.sum()),
                       percentiles_pp=[round(float(lo),2),round(float(hi),2)])
    return result


def signature():
    return {f:checksum(ROOT/f) for f in ('walking_signal/JOIN.md','walking_signal/join.py',
       'walking_signal/smooth.py','walking_signal/validation_lock.json','walking_signal/combined.json',
       'walking_signal/field.json','fix_trust/validation.json','fix_trust/validation_lock.json')}


def one(job):
    return {k:variants(job,k) for k in ('combined','field')}


def main():
    verify(HERE/'validation_lock.json',lock())
    verify(HERE/'join_lock.json',signature())
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,z in enumerate(pool.map(one,jobs)):
            rows.append(z)
            if i%15==0:print(i+1,flush=True)
    for k in ('combined','field'):
        items=[r[k] for r in rows]
        stats=package(items)
        stats['routes']=paired(items)
        old=json.loads((HERE/(k+'.json')).read_text('utf8'))
        gps=json.loads((ROOT/'fix_trust/validation.json').read_text('utf8'))[k]
        for yr in ('all','previous',*YEARS):
            m=stats['scores'][yr]
            for col in ('pass5','pass3','p90_m','median_m','floor_count'):
                assert old['scores'][yr]['new'][col]==m['normal'][col]
                if k=='combined':
                    assert gps['scores'][yr]['learned'][col]==m['learned_anchor'][col]
        for tag,x in stats['scores']['all'].items():
            print(k,tag,x['pass5'],x['pass3'],x['p90_m'],stats['motion'][tag]['ratio'],
                  stats['motion'][tag]['reverse_pct'],flush=True)
        verify(HERE/('join_'+k+'.json'),stats)


if __name__=='__main__':main()
