"""A fixed validation run on development recordings only. Do not read scoring records."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
from tracking.source import ROOT,LOCAL,dump
from tracking.score import checksum
from tracking.train import xy
from tracking.evaluate import evaluate
from paired.cache import record,load_geo,files
from paired.landings import connections
from paired.score import tables
from paired.revision import discordance
from paired.protected import protected_path
from paired.xy_radio import survey,estimates,adjust,SET
from channel_floor.model import fit,predict,validation_obs
from .model import correct

HERE=Path(__file__).resolve().parent

def freeze():
    names=['motion_history/'+f for f in ('model.py','run.py','PLAN.md')]
    names+=['paired/xy_radio.py','paired/bridge.py','paired/protected.py','channel_floor/model.py']
    return {k:checksum(ROOT/k) for k in names}

def predict_tracks(x,g,links,obs,floor_model,location_model):
    t=x[2]['t']
    p=predict(floor_model,obs,t)
    votes=estimates(location_model,obs)
    raw=protected_path(x,g,links)
    prior=protected_path(x,g,links,p)
    prev=adjust(prior,t,votes,*SET['regional'])
    paths=dict(sensor=raw,previous=prev)
    for key,age in [('single',0.),('history',12.),('long',24.)]:
        paths[key]=correct(prior,t,votes,memory=age)
        np.testing.assert_array_equal(paths[key][:,2],prev[:,2])
    return paths

def route(y,g):
    # For grouping only. Never an input of the estimator.
    values=np.c_[np.rint(xy(y,g['origin'])),y[:,3]].astype(int)
    key=tuple(map(tuple,values))
    return min(key, key[::-1])

def training_routes(g):
    keys=set()
    for file in sorted((LOCAL/'2022'/'train').glob('train-*.npz')):
        with np.load(file,allow_pickle=False) as z:keys.add(route(z['POSI'],g))
    return keys

def stats(e):
    v=tables(e)
    return {k:v[k] for k in ('references','pass5','joint_pct','pass3','floor_count',
                    'median_m','p90_m','missing','wrong_xy_only','wrong_floor_only','wrong_both')}

def audit(t,p,y,e,start):
    ix=t.searchsorted(y[1:,0],side='right')-1
    observed=np.r_[start,p[ix,2]]
    flip=np.diff(observed)!=0
    ok=np.isfinite(observed[1:])&np.isfinite(observed[:-1])
    same=e[:,2]==0
    loss=~((e[:,0]<=5)&(e[:,1]==1))
    step=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)
    return Counter(over_3m_steps=int((step>3.).sum()),steps=len(step),
        repeated_failures=int((loss[1:]&loss[:-1]).sum()),
        false_changes_at_stable_markers=int((same&flip&ok).sum()),
        stable_markers=int(same.sum()),missed_changes=int((~same&(~flip|~ok)).sum()),
        changes=int((~same).sum()))

def run():
    g=load_geo('2022')
    links=connections('2022')
    training=training_routes(g)
    clf=fit()
    spatial=survey(g)
    ids={}
    bags=[]
    for i in range(24):
        job='2022','validation',i
        x=record(job)
        paths=predict_tracks(x,g,links,validation_obs(i),clf,spatial)
        t=x[2]['t']
        # All estimates are complete before any labels or groups are loaded.
        y=np.load(files(job)[1],allow_pickle=False)
        key=route(y,g)
        if key in training:raise RuntimeError('Repeated training route')
        group=ids.setdefault(key,len(ids)+1)
        mask=np.ones(len(y)-1,dtype=bool)
        press='pressure' if np.isfinite(x[1]['p'][0]) else 'no_pressure'
        elapsed=y[1:,0]-x[3][0]
        selection={'all':mask,'route_'+str(group):mask,press:mask,'later':elapsed>60,
                  'first60':elapsed<=60,'change':np.diff(y[:,3])!=0,
                  press+'_later':elapsed>60,press+'_change':np.diff(y[:,3])!=0}
        for level in g['levels']:selection['level_'+str(int(level))]=y[1:,3]==level
        for method,path in paths.items():
            e=evaluate(t,path,y,g['origin'])
            bags.append((method,e,selection,audit(t,path,y,e,x[3][3])))
    result={}
    folds=Counter()
    for k in ids.values():
        folds[k]=sum(m=='previous' and 'route_'+str(k) in s for m,e,s,q in bags)
    for method in paths:
        selected=[(e,s,q) for m,e,s,q in bags if m==method]
        fields=sorted(set().union(*(set(s) for e,s,q in selected)))
        data={k:stats(np.vstack([e[s[k]] for e,s,q in selected if k in s])) for k in fields}
        a=Counter()
        for e,s,q in selected:a.update(q)
        data['audit']=dict(a)
        data['macro5']=round(100*np.mean([v['pass5']/v['references'] for k,v in data.items()
                      if k.startswith('route_')]),2)
        result[method]=data
        print(method,[(k,data[k]['pass5'],data[k]['p90_m']) for k in ('all','no_pressure','later','change')],
              data['macro5'],a['over_3m_steps'],flush=True)
    prev=json.loads((ROOT/'paired'/'validation_xy_radio.json').read_text())
    for k,v in result['previous']['all'].items():assert prev['scores']['regional']['all'][k]==v
    def errors(name):return np.vstack([e for m,e,s,q in bags if m==name])
    report=dict(validation_only=True,recordings=24,unique_train_routes=len(training),
                route_sizes=dict(folds),delta=discordance(errors('previous'),errors('history')),methods=result)
    return report

if __name__=='__main__':
    lock=HERE/'lock.json'
    if lock.exists():assert json.loads(lock.read_text())==freeze()
    else:dump(lock,freeze())
    data=run()
    target=HERE/'validation.json'
    if target.exists():assert json.loads(target.read_text())==json.loads(json.dumps(data))
    else:dump(target,data)
