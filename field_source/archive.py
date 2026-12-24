"""Analyze only the original, public training and development partitions."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from inertial_shift import audit as prev
from .core import replay,judge,explain,check

HERE=Path(__file__).resolve().parent
YEARS=prev.YEARS


def version():
    names=('archive.py core.py PLAN.md ../inertial_shift/aggregate.json ../inertial_shift/audit.py '
           '../motion_bank/prepare.py ../motion_bank/splits.json ../gap_control/prepare.py '
           '../field_timing/proxy.py ../walking_signal/fit.py ../walking_signal/validate.py '
           '../signal_match/train.py ../signal_match/features.py ../signal_match/tree.py '
           '../causal_audit/isolated.py ../corridor_bank/controller.py ../walking_signal/screen.py '
           '../tracking/train.py ../route_transfer/evaluate.py')
    return {k:sha256((HERE/k).read_bytes()).hexdigest() for k in names.split()}


def job_ok(job):
    s,branch,i=job
    check(type(i) is int and 0<=i<prev.count(s,branch),'Training and development only')


def digest(h,*data):
    for a in data:
        h.update(np.ascontiguousarray(a).tobytes())


def forecast(d,x,p,prefix):
    n=len(d['t'])
    args={k:d[k] for k in ('t','active','ref','start','prior')}
    view=replay(args,x,p,n)
    if prefix:
        early=replay(args,x,p,n//2)
        check(np.allclose(early,view[:len(early)],rtol=0.,atol=1.e-7,equal_nan=True),'Changed early display')
    return view


def original(job):
    job_ok(job)
    if job[1]=='train':
        a=prev.read(prev.proxy.cache(*job),'pts_field field')
        return a['pts_field'],a['field']
    a=prev.read(prev.gp.cache(job,'none'),'pts p')
    return a['pts'],a['p']


def freeze():
    train=prev.survey.ready()['files']
    dev=prev.rp.ready()
    records={}
    h=sha256()
    for branch in ('train','validation'):
        for s in YEARS:
            for i in range(prev.count(s,branch)):
                job=s,branch,i
                d,original_view=prev.record(job,train,dev)
                x,p=d['pts'],d['p']
                view=forecast(d,x,p,i==0)
                if branch=='train':
                    check(np.allclose(view[:,-1],original_view[:,0]+1j*original_view[:,1],
                          rtol=0.,atol=1.e-7,equal_nan=True),'Training proxy changed')
                records[job]=(d['t'],d['prior'][:,2],view,d['origin'])
                digest(h,x,p)
            print('Ready',branch,s,len(records),flush=True)
    return records,h.hexdigest()


def labels(job,files):
    job_ok(job)
    if job[1]=='train':
        f=prev.rp.p.path(job)
        check(files[f.name]==prev.rp.p.hashfile(f),'Changed training labels')
        return prev.read(f,'mark')['mark']
    from route_transfer.evaluate import truth
    return truth(job[0],job[2])


def score(job,row,x,p,files):
    t,floor,view,origin=row
    y=labels(job,files)[1:]
    q=prev.xy(y,origin)
    return judge(t,floor,view,x,p,y[:,0],y[:,3],q[:,0]+1j*q[:,1])


def save(name,doc):
    f=HERE/(name+'.json')
    if f.exists():
        check(json.loads(f.read_text('utf8'))==doc,'Non-reproducible')
    else:
        with f.open('x',encoding='utf8',newline='\n') as out:
            json.dump(doc,out,indent=2,allow_nan=False)
            out.write('\n')


def main():
    src=version()
    ref=json.loads(prev.REPORT.read_text('utf8'))
    check(ref['source']==prev.version(),'Rebuild previous report')
    records,seal=freeze()
    h=sha256()
    files=prev.rp.p.ready()
    results={}
    for branch in ('train','validation'):
        sites={s:Counter() for s in YEARS}
        total=Counter()
        for s in YEARS:
            for i in range(prev.count(s,branch)):
                job=s,branch,i
                x,p=original(job)
                digest(h,x,p)
                sites[s].update(score(job,records[job],x,p,files))
            expected=ref['results'][branch]['sites'][s]
            check((sites[s]['prior'],sites[s]['smooth'],sites[s]['n'])==
                  (expected['baseline']['joint5'],expected['common']['joint5'],expected['marks']),
                  'Prior display not reproduced')
            total.update(sites[s])
        explain(total)
        results[branch]=dict(sites=sites,all=total)
        print(branch,dict(total),flush=True)
    check(seal==h.hexdigest() and version()==src,'Inputs changed')
    save('archive',dict(source=src,candidate_digest=seal,prefix=10,results=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
