"""Aligned past-only displays. Save private outputs locally without marker coordinates."""
from pathlib import Path
import hashlib,json,os
import numpy as np
from threadpoolctl import threadpool_limits
from cross_support import evaluate as prior
from cross_support.evaluate import b,control,predict,policy

HERE=Path(__file__).resolve().parent
OUT=Path(os.getenv('LOCALAPPDATA',Path.home()/'.cache'))/'Jihagil'/'radio-shadow01'


def digest(path):
    raw=path.read_bytes()
    if path.suffix in ('.py','.md','.json'):
        raw=raw.replace(b'\r\n',b'\n')
    return hashlib.sha256(raw).hexdigest()


def code(*names):
    return {name:digest(HERE/name) for name in names}


def signature():
    return code('streams.py','PLAN.md','../cross_support/metrics.json','../cross_support/control.py',
                '../sequence_match/policy.py','../signal_sequence/control.py','../anchor_memory/base.py')


def jsonfile(path):
    return json.loads(path.read_text('utf8'))


def dump(path,data):
    path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n','utf8',newline='\n')


def file(job):
    if job[1]!='validation' or job not in b.p.pm.jobs():
        raise ValueError('Development only')
    return OUT/f'{job[0]}-{job[2]}.npz'


def ready():
    manifest=jsonfile(OUT/'streams.json')
    if manifest['code']!=signature() or len(manifest['files'])!=63:
        raise ValueError('Rebuild changed streams')
    return manifest['files']


def get(job,files):
    path=file(job)
    if digest(path)!=files[path.name]:
        raise ValueError('Unknown input')
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def branch(w,m,job,arc,markers):
    v=w['v'][b.MODES.index(m)]
    r=b.evaluation.stream(markers,job,m)
    a,base,_=policy.choose(w[m],v,b.c.load(job,m,arc.retrieval),b.ds.load(job,m,arc.weights))
    s=base['strict']
    d=control.evidence(s,v,r,a)
    g=control.follow(s,v,d['goal'],d['trust'],blend=.7,limit=8.,hold=4)
    return {m:g,m+'_v':v,m+'_landmark':d['goal'],m+'_quality':d['conf'],
            m+'_route':d['route'],m+'_score':d['quality']}


def main():
    src=signature()
    ref=jsonfile(prior.HERE/'metrics.json')
    arc=b.Archive()
    markers=predict.ready()
    if ref['source']!=prior.source() or ref['weights']!=dict(
            landmark=markers['weights'],alignment=arc.weights['weights']):
        raise ValueError('Baseline changed')
    OUT.mkdir(exist_ok=True,parents=True)
    files={}
    for job in b.p.pm.jobs():
        path=file(job)
        w=arc.raw(job)
        d=dict(t=w['t'],origin=w['origin'])
        for m in b.MODES:
            d.update(branch(w,m,job,arc,markers))
        if any(not np.isfinite(u).all() for u in d.values()):
            raise ValueError('Missing positions')
        np.savez(path,**d)
        files[path.name]=digest(path)
        if len(files)%15==0:
            print(len(files),'walks')
    if len(files)!=63 or src!=signature() or markers!=predict.ready() or arc.weights!=b.ds.output():
        raise ValueError('Snapshot changed')
    dump(OUT/'streams.json',dict(files=files,code=src))
    print(len(files),'walks',len(b.MODES),'conditions')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
