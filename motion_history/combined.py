"""Explore off-map recovery on the same development records only."""
from pathlib import Path
import json
import numpy as np
from collections import Counter
from .run import (HERE,ROOT,freeze,checksum,load_geo,training_routes,record,files,route,
                  connections,fit,survey,validation_obs,predict,estimates,protected_path,
                  adjust,SET,evaluate,audit,stats,discordance,dump)

from .relocate import relocate
from .continuity import limited

def run():
    g=load_geo('2022')
    links=connections('2022')
    clf=fit()
    loc=survey(g)
    ids={}
    bags=[]
    trained=training_routes(g)
    for i in range(24):
        job='2022','validation',i
        x=record(job)
        t=x[2]['t']
        obs=validation_obs(i)
        prior=protected_path(x,g,links,predict(clf,obs,t))
        support=estimates(loc,obs)
        original=adjust(prior,t,support,*SET['regional'])
        candidate,resets=relocate(t,prior,original,g,support)
        paths={'previous':original,'relocated':candidate,'combined':limited(t,candidate)}
        y=np.load(files(job)[1],allow_pickle=False)
        key=route(y,g)
        assert key not in trained
        group=ids.setdefault(key,len(ids)+1)
        present='pressure' if np.isfinite(x[1]['p'][0]) else 'no_pressure'
        later=(y[1:,0]-x[3][0])>60
        change=np.diff(y[:,3])!=0
        selection={'all':np.ones_like(later),'later':later,'first60':~later,
             'change':change,present:np.ones_like(later),present+'_later':later,
             present+'_change':change,'route_'+str(group):np.ones_like(later)}
        for floor in g['levels']:selection['level_'+str(int(floor))]=y[1:,3]==floor
        for k,path in paths.items():
            np.testing.assert_array_equal(path[:,2],original[:,2])
            e=evaluate(t,path,y,g['origin'])
            a=audit(t,path,y,e,x[3][3])
            step=np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)
            a['recoveries']=resets if k!='previous' else 0
            a['over_50m']=int((e[:,0]>50.).sum())
            a['over_100m']=int((e[:,0]>100.).sum())
            a['above_1_5m']=int((step>1.50001).sum())
            a['one_to_1_5m']=int(((step>1.)&(step<=1.50001)).sum())
            bags.append((k,e,selection,a))
    result={}
    for method in paths:
        selected=[(e,s,q) for m,e,s,q in bags if m==method]
        fields=sorted(set().union(*(set(s) for e,s,q in selected)))
        data={k:stats(np.vstack([e[s[k]] for e,s,q in selected if k in s])) for k in fields}
        a=Counter()
        for e,s,q in selected:a.update(q)
        data['audit']=dict(a)
        data['macro5']=round(100*np.mean([v['pass5']/v['references'] for k,v in data.items()
                      if k.startswith('route_')]),2)
        if method!='previous':
            def errors(name):return np.vstack([e for m,e,s,q in bags if m==name])
            data['delta']=discordance(errors('previous'),errors(method))
        result[method]=data
        print(method,data['all'],data['macro5'],data['audit'],data.get('delta',{}),flush=True)
    base=json.loads((HERE/'validation.json').read_text())['methods']['previous']
    for k,v in base.items():
        if k!='audit':assert result['previous'][k]==v
    assert result['relocated']==json.loads((HERE/'recovery.json').read_text())['relocated']
    return result

if __name__=='__main__':
    frozen=freeze()
    assert frozen==json.loads((HERE/'lock.json').read_text())
    for name in ('continuity.py','relocate.py','loss.py','combined.py','COMBINED.md','validation.json','recovery.json'):
        frozen['motion_history/'+name]=checksum(HERE/name)
    lock=HERE/'lock_combined.json'
    if lock.exists():assert json.loads(lock.read_text())==frozen
    else:dump(lock,frozen)
    data=run()
    file=HERE/'combined.json'
    if file.exists():assert json.loads(file.read_text())==data
    else:dump(file,data)
