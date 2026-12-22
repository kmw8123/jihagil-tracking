"""Collect magnetic measurements without loading any Wi-Fi or BLE arrays."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from signal_match.features import magnetic
from signal_match.train import source,target,train_fixes,N
from passage_match.train import YEARS,motion_file,apply_guard,inertial,load_config
from aihub71420.timing import hashfile,read,load,pm,ROOT

HERE=Path(__file__).resolve().parent
OUT=ROOT/'stride-field'


def path(job):
    yr,part,i=job
    if yr not in YEARS or not (part=='train' and i in range(N[yr]) or job in pm.jobs()):
        raise ValueError('Train and development walks only')
    return OUT/f'{yr}-{part}-{i}.npz'


def field(job,t):
    with np.load(source(job),allow_pickle=False) as a,np.load(target(job),allow_pickle=False) as b:
        mag,ok=magnetic(t,a['ACCE'],b['MAGN'])
    return dict(mag=mag[:,:3].astype('f4'),valid=ok)


def save(job,d):
    f=path(job)
    np.savez(f,**d)
    return hashfile(f)


def get(job,sig):
    f=path(job)
    if hashfile(f)!=sig['files'][f.name]:
        raise ValueError('Signal cache mismatch')
    return pm.load(f)


def manifest():
    x=json.loads((OUT/'inputs.json').read_text('utf8'))
    if x['source']!=hashfile(Path(__file__)):
        raise ValueError('Changed records loader')
    return x


def main():
    OUT.mkdir(exist_ok=True)
    inputs=dict(source=hashfile(Path(__file__)),files={},train=Counter(),validation=Counter())
    for yr in YEARS:
        for i in range(N[yr]):
            job=(yr,'train',i)
            d=pm.load(motion_file(yr,i))
            v=apply_guard(inertial(job,d),d['v'],*load_config())
            f=field(job,d['t'])
            inputs['files'][path(job).name]=save(job,dict(f,**d,active=v))
            inputs['train'].update(walks=1,frames=len(v),available=int(f['valid'].sum()))
        print(yr,dict(inputs['train']),flush=True)
    for job in pm.jobs():
        d=pm.load(pm.cache(job,'none'))
        f=field(job,d['t'])
        for mode in ('full','sparse'):
            np.testing.assert_array_equal(pm.load(pm.cache(job,mode))['t'],d['t'])
        inputs['files'][path(job).name]=save(job,dict(f,t=d['t'],origin=d['origin']))
        inputs['validation'].update(walks=1,frames=len(d['t']),available=int(f['valid'].sum()))
    if hashfile(Path(__file__))!=inputs['source']:
        raise ValueError('Changed loader')
    print('dev',dict(inputs['validation']),flush=True)
    (OUT/'inputs.json').write_text(json.dumps(inputs,indent=2),'utf8')


if __name__=='__main__':
    main()
