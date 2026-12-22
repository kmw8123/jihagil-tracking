"""Independent held-out buildings. Count every reference after the known starting point."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from itertools import groupby
import json,sys
import numpy as np
from .ingest import CACHE,HERE,split,refs
from tracking.source import ROOT,dump,sha
from tracking.score import checksum
from .localize import run
from .prepare import transform

def job(rows):
    net=dict(np.load(HERE/'speed.npz'))
    output=[]
    for row in rows:
        folder=row['part'];f=row['key']+'.npz'
        if folder=='test':
            with np.load(CACHE/'records'/folder/f) as r:d=transform(dict(r))
        else:
            with np.load(CACHE/'features'/folder/f) as r:d=dict(r)
        scores=run(d,row,net)
        output.append((row['level']<0,scores))
    return output

def stats(values):
    a=np.concatenate(values)
    finite=a[np.isfinite(a)]
    return dict(n=len(a),within3=int(sum(a<=3)),within5=int(sum(a<=5)),
         pct3=round(100*float(np.mean(a<=3)),3),pct5=round(100*float(np.mean(a<=5)),3),
         median_m=float(np.median(finite)) if len(finite) else None,
         p90_m=float(np.percentile(finite,90)) if len(finite) else None,
         no_fix=int(sum(~np.isfinite(a))),paths=len(values),
         path_macro5=100*float(np.mean([np.mean(x<=5) for x in values])))

def report(part):
    meta=json.loads((CACHE/'index.json').read_text())
    mapping=split(refs())
    assert len(meta)==10877 and all(mapping[x['site']]==x['part'] for x in meta)
    rows=sorted([r for r in meta if r['part']==part],key=lambda r:(r['site'],r['floor'],r['key']))
    jobs=[list(group) for _,group in groupby(rows,key=lambda r:(r['site'],r['floor']))]
    err=defaultdict(lambda:defaultdict(list))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(job,jobs):
            for below,values in batch:
                for key in values:
                    err['all'][key].append(values[key])
                    err['below_ground' if below else 'other'][key].append(values[key])
    return {group:{k:stats(ll) for k,ll in raw.items()} for group,raw in err.items()}

def lock():
    files=[*sorted(HERE.glob("*.py")),ROOT/'indoor_geometry/__init__.py',ROOT/'tracking/attitude.py',
           ROOT/'tracking/motion.py',ROOT/'tracking/source.py',HERE/'speed.npz',HERE/'fit.json',
           HERE/'splits.json',HERE/'validation.json',HERE/'PLAN.md']
    return dict(selected=json.loads((HERE/'validation.json').read_text())['selected'],
        model_files={p.relative_to(ROOT).as_posix():checksum(p) for p in files})

def main():
    part=sys.argv[1]
    target=HERE/(part+'.json')
    if part=='test':
        if json.loads((HERE/'lock.json').read_text())!=lock():raise ValueError('Freeze mismatch')
        chosen=lock()['selected']
        data=report(part)
        data['lock_sha256']=checksum(HERE/'lock.json')
    elif part=='validation':
        data=report(part)
        chosen=max(['mean','mode','mixture'],key=lambda k:(data['all'][k]['within5'],data['all'][k]['within3']))
    elif part=='freeze':
        if (HERE/'lock.json').exists():raise ValueError("Locked")
        dump(HERE/'lock.json',lock());return
    else:raise ValueError(part)
    data['selected']=chosen
    if target.exists():
        if json.loads(target.read_text())!=data:raise ValueError("Replay mismatch")
    else:dump(target,data)
    print(part,chosen,data['all'][chosen],data['below_ground'][chosen])
if __name__=='__main__':main()
