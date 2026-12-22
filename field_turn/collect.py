"""Read only training and prior development sensor streams. Never load position arrays here."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from stride_field.records import ROOT,YEARS,N,manifest,get,pm,hashfile,source,target
from .inertial import sense

HERE=Path(__file__).resolve().parent
OUT=ROOT/'field-turn'


def read(name):
    return json.loads((OUT/(name+'.json')).read_text('utf8'))


def save(name,data):
    (OUT/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False),'utf8')


def signature():
    return {k:hashfile(HERE/(k+'.py')) for k in ('inertial','collect')}


def path(job):
    year,part,i=job
    if year not in YEARS or not (part=='train' and i in range(N[year]) or job in pm.jobs()):
        raise ValueError('Expected a training or development walk')
    return OUT/f'{year}-{part}-{i}.npz'


def extract(job,t):
    path(job)
    with np.load(source(job),allow_pickle=False) as a,np.load(target(job),allow_pickle=False) as b:
        return sense(t,a['ACCE'],a['GYRO'],b['MAGN'])


def prepared():
    info=read('sensors')
    if info['source']!=signature() or len(info['files'])!=374:
        raise ValueError('Rebuild sensors')
    return info


def local(job,info):
    f=path(job)
    if hashfile(f)!=info['files'][f.name]:
        raise ValueError('Wrong sensor file')
    return pm.load(f)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    sig=manifest()
    meta=dict(source=signature(),files={},counts={})
    for part in ('train','validation'):
        meta['counts'][part]={}
        for year in YEARS:
            jobs=([(year,part,i) for i in range(N[year])] if part=='train' else
                  [j for j in pm.jobs() if j[0]==year])
            c=Counter()
            for job in jobs:
                t=get(job,sig)['t']
                d=extract(job,t)
                c.update(walks=1,ticks=len(t),strength=int(d['valid'].sum()),angle=int(d['usable'].sum()))
                f=path(job)
                np.savez(f,**d)
                meta['files'][f.name]=hashfile(f)
            print(part,year,dict(c),flush=True)
            meta['counts'][part][year]=c
    if (len(meta['files'])!=374 or signature()!=meta['source']
            or sum(x['ticks'] for x in meta['counts']['validation'].values())!=56533):
        raise ValueError('Sensor set changed')
    save('sensors',meta)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
