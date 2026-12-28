"""AS4 development replay only. All individual traces stay in process memory."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess

from ..velocity import nist, grade
from ..benchmarks import as4
from .measure import diagnose, summarize
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'summary.json'
WEIGHTS=Path(os.environ['JIHAGIL_DATA'])/'vertical_modes/landing-slope-v1.json'
require=as4.require


def read(p):
    return json.loads(p.read_text('utf8'))


def signature():
    ref=read(nist.OUTPUT)
    require(ref['archive_sha256']==as4.reference.SPEC[1] and
            ref['pace_sha256']==hashlib.sha256(nist.PACE.read_bytes()).hexdigest(),
            'Different archive or speed model')
    require(nist.fingerprint(WEIGHTS)=={k:ref[k] for k in ('source_sha256_lf','model_sha256')},
            'Different slope model or replay')
    require(grade.stamp()==read(grade.OUTPUT)['source_sha256_lf'],'Changed pressure definitions')
    return dict(sources={name:as4.digest(HERE/name) for name in
        ('PLAN.md','study.py','measure.py','../velocity/nist.json','../velocity/grade.json')},
        **{k:ref[k] for k in ('archive_sha256','pace_sha256','model_sha256')})


def forecast(z):
    out={}
    stamp=hashlib.sha256()
    for (task,device),entry in sorted(as4.index(z).items()):
        if task!='AS4':
            continue
        name=entry.filename.replace('_Sensors_','_Dots_')
        with z.open(name) as f:
            origin=next(as4.dot_reader(f))[1]
        data,samples=nist.observed(z.read(entry),origin)
        cmd=['node','--single-threaded',str(nist.HERE/'nist.mjs'),str(nist.PACE),str(WEIGHTS)]
        result=subprocess.run(cmd,input=data,stdout=subprocess.PIPE,check=True).stdout
        stamp.update(hashlib.sha256(result).digest())
        frames=tuple(zip(*json.loads(result),strict=True))
        require(len(frames)==2,'Missing comparator')
        sensor=np.frombuffer(data,dtype='<f8').reshape(-1,5)
        pressure=sensor[sensor[:,1]==6]
        t=pressure[:,0].astype(np.int64)
        p=grade.medians(t,pressure[:,2],int(sensor[-1,0]))
        require(len(p)==len(frames[0]),'Clock mismatch')
        stamp.update(p.astype('<f8').tobytes())
        out[device]=(name,origin,samples,frames,p)
        print('AS4 sensor replay',device,len(p),flush=True)
    require(len(out)==4,'Expected four simultaneous phones')
    return out,stamp.hexdigest()


def evaluate():
    before=signature()
    ref=read(nist.OUTPUT)['results']['AS4']['devices']
    pressure_ref=read(grade.OUTPUT)['coverage']
    streams={}
    with as4.reference.archive(offline=True) as z:
        cases,digest=forecast(z)
        for device,(name,origin,samples,frames,p) in cases.items():
            xyz,ms=nist.labels(z,'AS4',name,origin)
            parts=nist.groups(xyz,'AS4')
            motion=[nist.intervals(xyz,ms,v,parts) for v in frames]
            require(dict(samples=samples,**nist.table('AS4',motion))==ref[device],
                    'Earlier AS4 control did not reproduce')
            count=int(ms[-1]//500)
            require(pressure_ref[device]==dict(bins=count,available=int(np.isfinite(p[:count]).sum())),
                    'Different pressure coverage')
            streams[device]=diagnose(xyz,ms,parts,frames,p)
    require(before==signature(),'Changed replay sources')
    cases=[t for records in streams.values() for t in records]
    require(len(cases)==192,'Unexpected denominator')
    groups=Counter(r['next'] for r in cases)
    outputs={k:summarize([r for r in cases if r['next']==k]) for k in sorted(groups)}
    side={device:summarize(rows) for device,rows in streams.items()}
    return dict(**before,sensor_output_signature=digest,walks=1,devices=4,development=True,
        field_verified=False,independent_test=False,source_reproduced=True,
        groups=outputs,all=summarize(cases),by_device=side)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--save',action='store_true')
    args=cli.parse_args()
    r=evaluate()
    require(not OUT.is_symlink(),'Unexpected report link')
    if args.save and not OUT.exists():
        with OUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(r,f,allow_nan=False,indent=2)
            f.write('\n')
    else:
        require(read(OUT)==r,'Different results')
    print('Reproduced AS4 baseline and pressure summaries',
          {k:v['n'] for k,v in r['groups'].items()})
