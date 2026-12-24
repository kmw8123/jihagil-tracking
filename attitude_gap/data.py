"""Readers restricted to the pre-existing development partitions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile
import numpy as np
from heldout_sources.ipin2018 import SITE
from multifloor_heading.extract import PREFIX
from tracking.motion import encode,predict
from tracking.source import LOCAL,ROOT
from tracking.train import xy
from .model import check,sensors,old


HERE=Path(__file__).resolve().parent
YEARS=('2018','2019','2020','2022','2025')
LIMIT={'train':(22,50,78,89,72),'validation':(15,9,13,24,2)}
FILES=('attitude_gap/PLAN.md attitude_gap/data.py attitude_gap/model.py attitude_gap/run.py '
       'models/ipin2025/speed.npz tracking/train.py tracking/motion.py tracking/attitude.py '
       'tracking/source.py heldout_sources/ipin2018.py multifloor_heading/extract.py '
       'multifloor_heading/track.py heading_drift/model.py compass/features.py '
       'signal_match/extract.py signal_match/motion.py signal_match/baseline.py '
       'step_vector/run.py models/ipin2022/splits.json')


def jobs(part):
    check(part in LIMIT,'Development only')
    for year,n in zip(YEARS,LIMIT[part]):
        for i in range(n):
            yield year,part,i


def paths(job):
    yr,part,i=job
    check(yr in YEARS and part in LIMIT and type(i) is int and
          0<=i<LIMIT[part][YEARS.index(yr)],'Unsupported input')
    f=f'{part}-{i:03}.npz'
    a=SITE if yr=='2018' else LOCAL/yr
    b=LOCAL/'snapshots26'/yr
    track=f'pretrain-{i:03}.npz' if part=='train' else f'motion-{i:03}.npz'
    return a/part/f,a/'ahrs'/f,b/f,b/track


def fingerprint():
    return {k:sha256((ROOT/k).read_bytes()).hexdigest() for k in FILES.split()}


def digest(h,*arrays):
    for a in arrays:
        x=np.asarray(a)
        h.update(str((x.shape,x.dtype.str)).encode())
        h.update(x.tobytes())


def save(name,doc):
    p=HERE/name
    if p.exists():
        check(json.loads(p.read_text('utf8'))==doc,'Aggregate mismatch')
    else:
        with p.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')


def verify_missing(job):
    yr,part,i=job
    paths(job)
    check(yr=='2022','Unexpected empty AHRS source')
    row=json.loads((ROOT/'models/ipin2022/splits.json').read_text('utf8'))['splits'][part][i]
    prefix='2022_IPIN_Competition_Track03/'+PREFIX[yr][('train','validation').index(part)]
    with ZipFile(LOCAL/'2022_IPIN_Competition_Track03.zip') as archive:
        choices=[s for s in archive.namelist() if s.startswith(prefix) and
                 sha256(s.encode()).hexdigest()==row['source_id']]
        check(len(choices)==1,'Wrong development source')
        blob=archive.read(choices[0])
    check(sha256(blob).hexdigest()==row['sha256'],'Original source changed')
    out=Counter(checked=1)
    for k in ('AHRS','MAGN','PRES','ACCE','GYRO','GNSS'):
        token=k.encode()+b';'
        out[k+'_header']=int(token+b'AppTimestamp' in blob[:8192])
        out[k+'_rows']=len(re.findall(rb'(?m)^'+token,blob))
        check(out[k+'_header'] and (out[k+'_rows']==0)==(k in ('AHRS','MAGN','PRES')),
              'Unexpected source sensor')
    return out


def truth(job,start,h):
    with np.load(paths(job)[0],allow_pickle=False) as f:
        y=f['POSI']
    np.testing.assert_array_equal(y[0],start)
    digest(h,y)
    pts=xy(y,start[1:3])
    return y[:,0],pts[:,0]+1j*pts[:,1]


def load(job,h,speed,prefix):
    file,att,field,prior=paths(job)
    with np.load(prior,allow_pickle=False) as f:
        t,s,v=f['t'],f['start'],f['v']
    with np.load(file,allow_pickle=False) as f:
        r={k:f[k] for k in ('ACCE','GYRO','PRES')}
        if job[0]=='2018':
            a=f['AHRS']
    if job[0]!='2018':
        with np.load(att,allow_pickle=False) as f:
            a=f['a']
    with np.load(field,allow_pickle=False) as f:
        m=f['MAGN']
    digest(h,t,s,v,a,m,*r.values())
    # Use the frozen half-second clock. Do not read a single GNSS position.
    o=encode(dict(r,END=np.array([[t[-1]+.001]])),s[0])
    np.testing.assert_allclose(o['t'],t,rtol=0,atol=1.e-7)
    step=.5*predict(o,speed)
    def part(n):
        return sensors(t[:n],s[0],r['ACCE'],r['GYRO'],m)
    d=part(len(t))
    prev,ok=old(d,a)
    np.testing.assert_allclose(step*prev,v,atol=1.e-7,rtol=0)
    if prefix:
        n=len(t)//2
        d0=part(n)
        for k,x in d.items():
            np.testing.assert_allclose(d0[k],x[:n],atol=1.e-7,rtol=0)
    empty=len(a)==0
    stats=Counter(walks=1,ticks=len(t),prefix=int(prefix),empty=int(empty),
                  raw_ahrs=len(a),mag_empty=int(not len(m)),pressure_empty=int(not len(r['PRES'])),
                  inertial_ticks=int(d['gyro'].sum()),usable_mag_ticks=int(d['mag'].sum()),
                  direct_active=int(ok.sum()),missing_ticks=int((~ok).sum()),
                  empty_ticks=int(empty)*len(t),inactive_in_observed=int(not empty)*int((~ok).sum()),
                  simultaneous_ticks=int((~ok & ~d['mag']).sum()),
                  visible_with_inactive=int(not empty and not ok.all()))
    return d,step,a,s,stats
