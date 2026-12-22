"""Retrospective integration replay, conditioned on the declared sensor profile.
No knowledge of route coverage, route order, or post-start position is given to predict().
"""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .run import (read_local,geometry,field,segments,encode,channels,infer,variants,trials,
    evaluate,tables,COUNTS,checksum,ROOT,verify,HERE)
from .overlap import edges
from corridor_axis.soft import locate
from step_vector.run import weights,feats,fuse,xy_options
from heading_drift.arbiter import infer as choose
from magnetic_backup.export import load,infer as probabilities
from magnetic_backup.run import signals,predict as backup

class Classifier:
    def __init__(self,name):
        self.w=load(name)
        self.classes_=self.w['levels']
    def predict_proba(self,x):
        return probabilities(x,self.w)

def predict(gyro,x,start,g,links,axis,extras=None):
    if not gyro:
        if extras is None:raise ValueError('Raw magnetic observations required')
        # Registry indicates no gyro or pressure, so use the no-gyro pathway.
        models=[Classifier('field'),Classifier('field_rss')]
        t,paths=backup(x,extras,start,g,links,models)
        return t,paths['field_rss']
    a=x['AHRS']
    r={k:x[k] for k in ('ACCE','GYRO','PRES','GNSS')}
    o=encode(r,start[0])
    d=channels(r,o,start,g,a)
    d['floor']=infer(r,o,start,g,a)
    direct=variants(o,d,a)[0]['direct']
    p,q=[locate(item,g,links,start[3],atlas=axis,**xy_options())[0] for item in (d,direct)]
    path=fuse(p,q,choose(feats(p,q,d,direct,g),weights()))
    return d['t'],trials(path,o,d,start,a)['motion']

def one(task):
    site,aux=task
    tr=[(r['POSI'],r['PRES']) for _,r in read_local('train',site)]
    g,links,_=geometry(tr)
    axis=field(g,segments([y for y,p in tr],g['origin']))
    # Labels and coverage are used strictly for scoring.
    known=set()
    for y,_ in tr:
        for a,b in edges(tuple(map(tuple,y[:,1:4]))):known.update(((a,b),(b,a)))
    rows=[]
    for name,x in read_local('validation',site):
        y=x.pop('POSI')
        gyro=name not in ('validation-000','validation-006','validation-007')
        assert gyro==bool(len(x['GYRO']))
        t,path=predict(gyro,x,y[0].copy(),g,links,axis,aux.get(name))
        score=evaluate(t,path,y,g['origin'])
        seen=np.array([e in known for e in edges(tuple(map(tuple,y[:,1:4])))])
        allrows=np.ones(len(score),bool)
        change=np.diff(y[:,3])!=0
        masks={'all':allrows,site:allrows,'seen_pair':seen,'unseen_pair':~seen,
               'change':change,'later':y[1:,0]-y[0,0]>60}
        sensor='gyro' if gyro else 'no_gyro'
        masks[sensor]=allrows
        masks[sensor+'_unseen']=~seen
        masks[sensor+'_change']=change
        if site!='CAR':
            masks['multi']=allrows
            masks['multi_'+sensor]=allrows
            masks['multi_'+sensor+'_seen']=seen
            masks['multi_'+sensor+'_unseen']=~seen
        jump=int((np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)>3).sum())
        rows.append((score,masks,jump))
    return rows

def lock():
    return {p:checksum(ROOT/p) for p in ('transfer17/INTEGRATE.md','transfer17/combined.py',
        'transfer17/fusion_lock.json','transfer17/overlap.py','magnetic_backup/lock.json',
        'magnetic_backup/export.py','magnetic_backup/field.npz','magnetic_backup/field_rss.npz',
        'corridor_axis/soft.py','heading_drift/rank.npz')}

if __name__=='__main__':
    verify(HERE/'combined_lock.json',lock())
    from heldout_sources.ipin2017 import building_of
    aux={n:p for n,p in signals() if n.startswith('validation-')}
    jobs=[(s,{n:p for n,p in aux.items() if building_of(n)==s}) for s in COUNTS['train']]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for q in pool.map(one,jobs) for r in q]
    assert len(rows)==9
    results={}
    for k in sorted(set().union(*(m for _,m,_ in rows))):
        score=np.vstack([a[m[k]] for a,m,_ in rows if k in m])
        if len(score):results[k]=tables(score)
    a=json.loads((HERE/'fusion.json').read_text())['gyro']['tapered']
    b=json.loads((ROOT/'magnetic_backup/validation.json').read_text())['missing_gyro']['all']['field_rss']
    assert a==results['gyro'] and b==results['no_gyro']
    assert results['unseen_pair']['references']==212
    for k,v in results.items():print(k,v['references'],v['floor_count'],v['pass5'],v['pass3'],v['missing'])
    verify(HERE/'combined.json',dict(scores=results,jumps_over_3m=sum(j for _,_,j in rows)))
