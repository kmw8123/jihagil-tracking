"""Freeze the previous decision stream without consulting validation coordinates."""
import json
from pathlib import Path
import numpy as np
from turn_arrival import guard,outline,exterior,replay,map_eval
from turn_arrival.storage import (SITE,MODES,pm,verified,hashfile,read,train_fixes,get,manifest,ctl)
from stride_field.records import ROOT,YEARS,N
from field_timing import proxy
from field_timing.train import read as history
from aihub71420 import advantage_data as wifi
from aihub71420.timing import read as station

HERE=Path(__file__).resolve().parent
OUT=ROOT/'wall-field'


def load(stem):
    return json.loads((OUT/(stem+'.json')).read_text('utf8'))


def save(stem,o):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/(stem+'.json')).write_text(json.dumps(o,allow_nan=False,indent=2),'utf8')


def source():
    return dict(control=hashfile(HERE/'control.py'),previous=map_eval.signature(),
        results=hashfile(HERE.parent/'turn_arrival'/'metrics.json'),
        proxy=hashfile(Path(proxy.__file__)),radio=hashfile(Path(wifi.__file__)))


def file(job):
    year,part,i=job
    if year not in YEARS or not (part=='train' and i in range(N[year]) or job in pm.jobs()):
        raise ValueError('Out of scope')
    return OUT/f'{year}-{part}-{i}.npz'


def inputs(job,files):
    return verified(file(job),files)


def store(job,files,d,v,views):
    path=file(job)
    if not np.isfinite(v).all() or any(a.shape!=(len(d['t']),3) or (job[1]!='train' and not np.isfinite(a).all()) for a in views.values()):
        raise ValueError('Invalid display')
    np.savez(path,t=d['t'],origin=d['origin'],v=v,**views)
    files[path.name]=hashfile(path)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    sig=manifest()
    src=source()
    old=read('replay')
    ref=json.loads((HERE.parent/'turn_arrival'/'metrics.json').read_text('utf8'))
    if old['source']!=replay.signature() or ref['exterior']['source']!=src['previous']:
        raise ValueError('Baseline changed')
    controls=history('proxy')
    radio=station('advantage-data')
    if controls['code']!=src['proxy'] or radio['source']!=src['radio']:
        raise ValueError('Proxy source changed')
    files={}
    for year in YEARS:
        for k in range(N[year]):
            job=year,'train',k
            d=get(job,sig)
            on=verified(wifi.train_file(year,k),radio['walks'])
            off=verified(proxy.file(year,k),controls['files'])
            np.testing.assert_array_equal(on['t'],d['t'])
            for w in (on,off):
                np.testing.assert_array_equal(w['active'],d['active'])
            store(job,files,d,d['active'],dict(on=on['screen'],off=off['screen']))
        print('training',year,N[year],flush=True)
    origin=get((SITE,'train',0),sig)['origin']
    plan,_=outline.plan(origin)
    anchors=outline.landmarks(plan,list(train_fixes(SITE)),origin)
    for job in pm.jobs():
        d=get(job,sig)
        if job[0]==SITE:
            with np.load(pm.source(job),allow_pickle=False) as raw:
                gps=exterior.locate(d['t'],raw['GNSS'],origin)
        views={}
        motions=[]
        for m in MODES:
            a=verified(replay.path(job,m),old['files'])['baseline']
            with np.load(pm.cache(job,'full' if m=='fast' else m),allow_pickle=False) as stream:
                np.testing.assert_array_equal(d['t'],stream['t'])
                v=stream['active']
                motions.append(v)
            if job[0]==SITE:
                a=guard.alternatives(plan,anchors,a,v,gps)['propagated']
            views[m]=a
        store(job,files,d,np.array(motions),views)
    if len(files)!=374 or source()!=src:
        raise ValueError('Incomplete inputs')
    save('control',dict(source=src,files=files))
    print('screens verified',len(files))


if __name__=='__main__':
    main()
