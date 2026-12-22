"""Replay on the 63 development records; training data never enter persistent output."""
import json
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np

from signal_match.train import source,train_fixes,xy,YEARS
from signal_match.motion import motion_file
from tracking.motion import median_pressure
from gap_control.prepare import cache,load,jobs,verify,score,package,paired,ROOT,checksum
from gap_control.online import frames
from gap_control.ledger import returns
from level_evidence.continuity.evidence import observe
from level_evidence.continuity.policy import inputs
from paired.score import tables
from .model import make_bank,match,decide,recent,adjust

HERE=Path(__file__).parent
POLICIES=('brief','confirm','persist')


def lock():
    return {name:checksum(ROOT/name) for name in (
        'landing_context/model.py','landing_context/validate.py','landing_context/guard.py',
        'landing_context/corroborated.py','gap_control/online.json','gap_control/online_lock.json',
        'gap_control/ledger.py','level_evidence/continuity/policy.py',
        'level_evidence/continuity/evidence.py','stable_level/evidence.py',
        'signal_match/train.py','signal_match/motion.py','tracking/motion.py')}


def height(job,t):
    with np.load(source(job),allow_pickle=False) as f:
        p=median_pressure(f['PRES'],t)
    return -8434.5*np.log(np.where(p>0,p,np.nan)/1000.)


@lru_cache(None)
def train(year):
    if year not in YEARS:raise ValueError('No survey')
    rows=[]
    for j,y in enumerate(train_fixes(year)):
        changes=np.flatnonzero(y[1:,3]!=y[:-1,3])
        if not len(changes):continue
        m=load(motion_file(year,j))
        z=xy(y,m['origin'])
        z=z[:,0]+1j*z[:,1]
        h=height((year,'train',j),y[:,0])
        ix=m['t'].searchsorted(y[:,0],side='right')
        travel=np.r_[0.,np.cumsum(abs(m['v']))]
        for i in changes:
            rows.append((y[i,3],y[i+1,3],z[i],z[i+1],ix[i+1]-ix[i],
                         travel[ix[i+1]]-travel[ix[i]],h[i+1]-h[i]))
    b=make_bank(rows)
    aggregate=dict(pairs=len(rows),used=len(b.src),barometric=int(np.isfinite(b.rise).sum()),
                   median_seconds=float(np.median(b.ticks)*.5),
                   median_walk=round(float(np.median(b.walk)),3),
                   median_chord=round(float(np.median(abs(b.enter-b.leave))),3))
    return b,aggregate


def context(job,d,screen,bank):
    if job not in jobs():raise ValueError('Development records only')
    if job[0]!='2022' or bool(d['pressure']):return None
    row=observe(job,d,screen)
    old,valid,best,s,_=inputs(row)
    _,w=match(bank,screen,d['v'],np.full(len(screen),np.nan),old,best)
    return screen[:,2],valid,best,s,row,w


def predict(job,d,screen,bank):
    h=height(job,d['t'])
    level=screen[:,2]
    a,q=match(bank,screen,d['v'],h,recent(level),level)
    shifted=adjust(screen,a,q,d['ref'].item())
    aux=context(job,d,screen,bank)
    if aux is not None:aux=(*aux[:4],aux[4]['pending'],aux[5])
    paths=dict(prior=screen,landing=shifted)
    for k in POLICIES:
        updated=level if aux is None else decide(*aux,k)
        paths[k]=np.c_[screen[:,:2],updated]
        if k=='persist':paths['joint']=np.c_[shifted[:,:2],updated]
    return paths


def evaluate(replay=predict):
    rows=[]
    switches={}
    for job in jobs():
        d=load(cache(job,'full'))
        screen=load(frames(job,'full'))['selective']
        paths=replay(job,d,screen,train(job[0])[0])
        for k,p in paths.items():
            cost=switches.setdefault(k,Counter())
            cost.update(returns(p[:,2]))
            cost['floor_ticks']+=int((p[:,2]!=screen[:,2]).sum())
            cost['xy_ticks']+=int((np.linalg.norm(p[:,:2]-screen[:,:2],axis=1)>.1).sum())
        rows.append(score(job,d,paths))
    r=package(rows)
    r['routes']=paired(rows)
    r['cost']=switches
    r['survey']={year:train(year)[1] for year in YEARS}
    ref=json.loads((ROOT/'gap_control/online.json').read_text('utf8'))['full']
    for yr,table in r['scores'].items():
        assert table['prior']==ref['scores'][yr]['selective']
    before,after=[],[]
    for row in rows:
        m=row[0][2]['prior'][:,2]==1
        before.append(~m&np.r_[m[1:],False])
        after.append(~m&np.r_[False,m[:-1]])
    r['around']={}
    for k,v in r['scores']['all'].items():
        e=np.vstack([row[0][2][k] for row in rows])
        r['around'][k]={g:tables(e[mask]) for g,mask in
                        [('before',np.concatenate(before)),('change',e[:,2]==1),
                         ('after',np.concatenate(after))]}
        print(k,*[v[key] for key in ('pass5','pass3','floor_count','gain','loss','changes_joint')],
              [s['pass5'] for s in r['around'][k].values()],r['cost'][k],flush=True)
    return r


if __name__=='__main__':
    verify(HERE/'lock.json',lock())
    verify(HERE/'validation.json',evaluate())
