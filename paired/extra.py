"""Optional, building-specific radio recovery. Frozen before historical replay."""
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
from collections import Counter
import os,sys,json
import numpy as np
from channel_floor.model import fit,predict,validation_obs,extract
from .cache import record,slots,HERE,ROOT,checksum,dump
from .channel import alternatives
from .recover import setup,jobs
from .revision import fingerprint,variants,discordance
from .bridge import locate
from .compare import xy_options
from .score import groups,collect

def lock():
    orig=fingerprint()
    assert orig==json.loads((HERE/'lock_v3.json').read_text())
    for name in ('channel_floor/model.py','paired/channel.py','paired/extra.py','paired/recover.py',
             'paired/RECOVERY.md','paired/channel_validation.json','paired/map_validation.json'):
        orig[name]=checksum(ROOT/name)
    return orig

def instance(item):
    job,p,method=item
    if p is None:
        x=record(job)
        b=x[-1]
        v=variants(job,x)
        paths={'base':b,'combined':v['combined'],'radio':v['combined']}
        j=None
    else:
        x,g,links,f,ev=setup(job)
        d=x[2]
        opts=alternatives(f,g['levels'],ev,p)
        if method=='v3':raise ValueError('No radio method selected')
        if not np.isfinite(p).any():opts[method]=f
        paths={'base':x[-1]}
        for k,fl in [('combined',f),('radio',opts[method])]:
            paths[k]=locate({**d,'floor':fl},g,links,x[3][3],**xy_options())[0]
        j={k:int(np.count_nonzero(np.diff(v[:,2]))) for k,v in paths.items()}
    rows=list(groups(job,x,paths))
    e={k:v for k,name,v in rows if name=='all'}
    if j is not None:
        j['coverage']=int(np.isfinite(p).all(1).sum())
        j['timestamps']=len(p)
        j['observed_reference_changes']=int(np.sum(e['base'][:,2]))
        for k,v in e.items():
            failures=v[:,1]!=1
            j[k+'_continuing']=int(np.sum(failures[1:]&failures[:-1]))
            j[k+'_wrong']=int(failures.sum())
            j[k+'_pass5']=int(np.sum((v[:,0]<=5)&~failures))
    return rows,j,discordance(e['base'],e['radio'])

def run(part):
    method=json.loads((HERE/'channel_validation.json').read_text())['selected']
    clf=fit()
    effective=jobs(part)
    if part=='test':
        with ZipFile(os.environ['JIHAGIL_ARCHIVE']) as z:
            names=sorted(n for n in z.namelist() if '(final test)/' in n and n.endswith('.txt'))
            assert len(names)==3
            obs={job:extract(z.read(names[job[2]])) for job in effective}
    else:obs={job:validation_obs(job[2]) for job in effective}
    inputs=[]
    for job in slots(part):
        p=predict(clf,obs[job],record(job)[2]['t']) if job in obs else None
        inputs.append((job,p,method))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(instance,inputs))
    out=collect(v for v,j,q in rows)
    original=json.loads((HERE/(part+'_v3.json')).read_text())['results']
    for k in ('combined','base'):assert original[k]==out[k]
    changes=Counter()
    for v,j,q in rows:changes.update(q)
    report=dict(selected=method,pressure_missing=[j for v,j,q in rows if j is not None],delta=dict(changes),
             results=out['radio'])
    path=HERE/(part+'_extra.json')
    if path.exists():assert json.loads(path.read_text())==report
    else:dump(path,report)
    for k in ('all','change','no_pressure'):print(part,method,k,out['radio'][k])
    print(changes)
    if part=='test':print(report['pressure_missing'])

if __name__=='__main__':
    cmd=sys.argv[1]
    target=HERE/'lock_extra.json'
    if cmd=='freeze':
        if target.exists():raise ValueError('Frozen')
        dump(target,lock())
    elif cmd=='test':
        assert lock()==json.loads(target.read_text())
        run(cmd)
    elif cmd=='validation':run(cmd)
    else:raise ValueError(cmd)
