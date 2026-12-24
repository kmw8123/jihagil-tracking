"""Re-parse anonymous Wi-Fi/BLE from receipt time. No magnetometer clock."""
from collections import Counter
import numpy as np
import json
from slot_signal.extract import packets,records
from . import sensors,check,read,save,stamp,digest,SITES,LOCAL

ROOT=LOCAL/'signals'


def version():
    return stamp('PLAN.md __init__.py packets.py ../signal_match/extract.py ../slot_signal/extract.py '
           '../heldout_sources/ipin2018.py ../multifloor_heading/extract.py '+
           ' '.join('../models/ipin'+s+'/splits.json' for s in SITES[1:]))


def file(job):
    sensors.paths(job)
    s,part,i=job
    return ROOT/f'{s}-{part}-{i}.npz'


def compress(raw):
    t,scan,db,source,kind=raw.T
    # Do not count a repeated cached Wi-Fi measurement as a fresh fix.
    last={}
    keep=np.ones(len(t),bool)
    for j in np.flatnonzero((kind==0)&(scan>0)):
        if last.get(source[j])==scan[j]:
            keep[j]=False
        last[source[j]]=scan[j]
    return dict(time=t[keep],db=db[keep].astype('f4'),source=source[keep].astype('i4'),
               kind=kind[keep].astype('i1'))


def main():
    src=version()
    ROOT.mkdir(exist_ok=True,parents=True)
    check(not ROOT.is_symlink(),'Private cache')
    keys={}
    counts={part:Counter() for part in ('train','validation')}
    for s in SITES:
        codes={}
        for part in counts:
            before=len(codes)
            for i,blob in records(s,part):
                target=file((s,part,i))
                raw,_=packets(blob,codes,part=='train')
                a=compress(raw)
                if target.exists():
                    with np.load(target,allow_pickle=False) as ref:
                        check(set(ref.files)==set(a),'Key mismatch')
                        for k,v in a.items():
                            np.testing.assert_array_equal(ref[k],v)
                else:
                    np.savez_compressed(target,**a)
                keys[target.name]=digest(target)
                counts[part].update(walks=1,events=len(a['db']),repeats=len(raw)-len(a['db']))
            if part=='validation':
                check(len(codes)==before,'Query source entered map')
            print(s,part,dict(counts[part]),flush=True)
    check(len(keys)==374 and version()==src,'Incomplete scan')
    f=ROOT/'manifest.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==keys,'Signal records changed')
    else:
        f.write_text(json.dumps(keys,sort_keys=True),'utf8')
    save('packets',dict(source=src,counts=counts,index=digest(f)))


def ready():
    f=ROOT/'manifest.json'
    check(read('packets')['index']==digest(f) and read('packets')['source']==version(),'Signals')
    return json.loads(f.read_text('utf8'))


def load(job,index):
    f=file(job)
    check(index[f.name]==digest(f),'Changed signals')
    with np.load(f,allow_pickle=False) as data:
        a=dict(data)
    a['age']=np.zeros(len(a['time']),np.float32)
    return a


def sparse(a,start):
    b=(a['kind']==0)&(a['time']>start)
    ticks=np.unique(a['time'][b])
    used=[]
    for t in ticks:
        if not used or t>=used[-1]+30.:
            used.append(t)
    keep=b&np.isin(a['time'],used)
    return {k:v[keep] for k,v in a.items()}


if __name__=='__main__':
    main()
