"""Freeze four earlier displays from their source outputs, without reading marker labels."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from field_timing.train import verified,read
from field_timing.audit import file,setup,prediction,pos
from field_timing.compare import evidence,adjust
from aihub71420.advantage import render,decide
from aihub71420.timing import read as timing,load as cached
from stride_field.merge import display
from stride_field.replay import previous,summary,motion,score_walk,pm,get,manifest
from stride_field.records import ROOT,hashfile

HERE=Path(__file__).resolve().parent
OUT=ROOT/'motion-consistency'
ARMS=('full','sparse','none','fast')


def path(job,mode):
    if job not in pm.jobs() or mode not in ARMS:
        raise ValueError('Only existing validation walks')
    return OUT/f'{mode}-{job[0]}-{job[2]}.npz'


def result(key):
    return json.loads((OUT/(key+'.json')).read_text('utf8'))


def load_control():
    meta=result('control')
    if meta['source']!=hashfile(Path(__file__)) or len(meta['files'])!=len(pm.jobs())*len(ARMS):
        raise ValueError('Rebuild controls')
    return meta['files']


def zone(w,data):
    a,active,_=evidence(w,data)
    return adjust(w,w['route'],a,active,False)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    _,p=setup()
    files=read('views')
    members=previous()[1]
    sig=timing('timing')
    meta=dict(source=hashfile(Path(__file__)),files={})
    for i,job in enumerate(pm.jobs()):
        data=prediction(job,p)
        for mode in pm.MODES:
            w=verified(file(job,mode),files)
            raw=cached(job,mode,sig)
            np.testing.assert_array_equal(w['active'],raw['active'])
            def save(arm,view):
                dst=path(job,arm)
                np.savez(dst,screen=view,active=raw['active'],level=raw['level'],take=raw['take'],
                         target=raw['goal'],fix=raw['fix'],prior=raw['prior'])
                meta['files'][dst.name]=hashfile(dst)
            save(mode,zone(w,data))
            if mode=='full':
                fast=render(raw['screen'],*decide(raw,members),'balanced')
                v=dict(w,screen=fast)
                v['route']=display(v,evidence(v,data)[0])
                save('fast',zone(v,data))
        if i%15==14:
            print('walks',i+1,flush=True)
    if meta['source']!=hashfile(Path(__file__)):
        raise ValueError('Source change')
    (OUT/'control.json').write_text(json.dumps(meta,indent=2),'utf8')
    print('saved',len(meta['files']))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
