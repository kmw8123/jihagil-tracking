"""Replay the validated optional support branch on identical sensor timestamps."""
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json,os,sys
import numpy as np
from .cache import record,load_geo,slots,HERE,dump
from .xy_radio import survey,estimates,adjust,lock,SET
from .landings import connections
from .protected import protected_path
from .revision import discordance
from .score import groups,collect
from channel_floor.model import extract,validation_obs,fit,predict

def track(x,geo,links,radio=None,support=None):
    path=protected_path(x,geo,links,radio)
    if support is not None:
        if not np.array_equal(geo['levels'],[0,1,2]):raise ValueError('This survey is building-specific')
        mode=json.loads((HERE/'validation_xy_radio.json').read_text())['best']
        if SET[mode]:path=adjust(path,x[2]['t'],support,*SET[mode])
    return path

def one(item):
    job,p,support=item
    x=record(job)
    path=track(x,load_geo(job[0]),connections(job[0]),p,support)
    rows=list(groups(job,x,dict(base=x[-1],assisted=path)))
    allrows={k:v for k,s,v in rows if s=='all'}
    d=discordance(allrows['base'],allrows['assisted'])
    return rows,d

def run(part,models,pool):
    clf,loc=models
    tasks=list(slots(part))
    subset=[j for j in tasks if j[0]=='2022']
    if part=='test':
        with ZipFile(os.environ['JIHAGIL_ARCHIVE']) as z:
            names=sorted(n for n in z.namelist() if '(final test)/' in n and n.endswith('.txt'))
            assert len(names)==3
            obs={j:extract(z.read(names[j[2]])) for j in subset}
    else:obs={job:validation_obs(job[2]) for job in subset}
    inputs=[]
    for job in tasks:
        if job in obs:
            p=predict(clf,obs[job],record(job)[2]['t'])
            support=estimates(loc,obs[job])
        else:p=support=None
        inputs.append((job,p,support))
    rows=list(pool.map(one,inputs))
    data=collect(v for v,q in rows)
    assert data['base']==json.loads((HERE/(part+'_baseline.json')).read_text())
    previous=json.loads((HERE/(part+'_xy_radio.json')).read_text())
    assert data['assisted']['2022']==previous['scores'][previous['best']]['all']
    changes=Counter()
    for _,q in rows:changes.update(q)
    report=dict(delta=dict(changes),results=data['assisted'])
    path=HERE/(part+'_assisted.json')
    if path.exists():assert json.loads(path.read_text())==report
    else:dump(path,report)
    print(part,changes,flush=True)
    for k in ('all','change','no_pressure'):print(k,report['results'][k],flush=True)

if __name__=='__main__':
    assert lock()==json.loads((HERE/'lock_xy_radio.json').read_text())
    assert sys.argv[1:] and set(sys.argv[1:])<={'test','validation'}
    models=(fit(),survey(load_geo('2022')))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for part in sys.argv[1:]:run(part,models,pool)
