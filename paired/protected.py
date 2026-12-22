"""Late evidence of level is not evidence of a current connector crossing."""
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
from collections import Counter
import os,sys,json
import numpy as np
from channel_floor.model import fit,predict,validation_obs,extract
from .cache import record,slots,HERE,ROOT,checksum,dump
from .channel import confirm
from .recover import jobs
from .extra import lock
from .revision import discordance
from .score import groups,collect
from .landings import connections
from .compare import xy_options
from .bridge import locate
from floorflow.v3 import infer
from multifloor_heading.track import load_geo

def protected_path(x,geo,links,radio=None):
    r,o,d,s,a,b=x
    path=locate(d,geo,links,s[3],**xy_options())[0]
    if radio is None or np.isfinite(o['p'][0]) or not np.isfinite(radio).any():return path
    if not np.array_equal(geo['levels'],[0,1,2]) or radio.shape!=(len(path),3):
        raise ValueError('Invalid site vocabulary or receiver clock')
    if json.loads((HERE/'channel_validation.json').read_text())['selected']!='strict':
        raise ValueError('Unexpected validation choice')
    f=infer(r,o,s,geo,a)
    fixed=confirm(f,geo['levels'],radio,.70,32)
    use=np.isfinite(path).all(axis=1)
    path[use,2]=fixed[use]
    return path

def instance(item):
    job,p=item
    x=record(job)
    improved=protected_path(x,load_geo(job[0]),connections(job[0]),p)
    rows=list(groups(job,x,dict(base=x[-1],protected=improved)))
    allrows={k:v for k,s,v in rows if s=='all'}
    return rows,discordance(allrows['base'],allrows['protected'])

def run(part):
    clf=fit()
    affected=jobs(part)
    if part=='test':
        with ZipFile(os.environ['JIHAGIL_ARCHIVE']) as z:
            names=sorted(n for n in z.namelist() if '(final test)/' in n and n.endswith('.txt'))
            assert len(names)==3
            obs={j:extract(z.read(names[j[2]])) for j in affected}
    else:obs={job:validation_obs(job[2]) for job in affected}
    inputs=[]
    for job in slots(part):
        p=predict(clf,obs[job],record(job)[2]['t']) if job in obs else None
        inputs.append((job,p))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(instance,inputs))
    data=collect(v for v,q in rows)
    v3=json.loads((HERE/(part+'_v3.json')).read_text())['results']
    extra=json.loads((HERE/(part+'_extra.json')).read_text())['results']
    assert data['base']==v3['base']
    for group,v in data['protected'].items():
        assert v['floor_count']==extra[group]['floor_count']
        assert all(v[key]==v3['xy'][group][key] for key in ('median_m','p90_m','xy_count'))
    changes=Counter()
    for v,q in rows:changes.update(q)
    report=dict(delta=dict(changes),results=data['protected'])
    path=HERE/(part+'_protected.json')
    if path.exists():assert json.loads(path.read_text())==report
    else:dump(path,report)
    for k in ('all','change','no_pressure'):print(part,k,report['results'][k])
    print(changes)

if __name__=='__main__':
    orig=lock()
    assert orig==json.loads((HERE/'lock_extra.json').read_text())
    orig['paired/protected.py']=checksum(HERE/'protected.py')
    target=HERE/'lock_protected.json'
    if sys.argv[1]=='freeze':
        if target.exists():raise ValueError('Already locked')
        dump(target,orig)
    elif sys.argv[1] in ('test','validation'):
        assert json.loads(target.read_text())==orig
        run(sys.argv[1])
    else:raise ValueError(sys.argv[1])
