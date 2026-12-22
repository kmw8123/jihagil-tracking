"""Diagnose remaining misses at real markers after a locked stream replay."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import numpy as np
from signal_match.score import source,known,seq,undirected
from .view import (HERE,ROOT,YEARS,VAL,checksum,verify,load,dest,cache,mode,local,
                   asset,predfile,display,smooth)
from .fit import xy


def one(job):
    src=load(dest(job))
    d=mode(src,'field')
    d['prior']=np.c_[src['plain'][:,:2],src['prior'][:,2]]
    pts=asset(job[0],'combined')[1]
    p=load(predfile(job))['combined']
    z=local(d,pts,p)
    out=smooth(d,display(d,z,True))
    raw=display(d,z,True)
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    q=seq(y)
    _,edges,_=known(job[0])
    seen=np.array([undirected(pair) in edges for pair in zip(q,q[1:])])
    j=d['t'].searchsorted(y[1:,0],side='right')-1
    if j.min()<0 or np.max(y[1:,0]-d['t'][j])>.501:raise ValueError('Unmatched marker')
    same=out[j,2]==y[1:,3]
    ref=xy(y[1:],d['origin'])
    err=np.linalg.norm(out[j,:2]-ref,axis=1)
    without_screen=np.linalg.norm(raw[j,:2]-ref,axis=1)
    uncapped=abs(z[j]-ref[:,0]-1j*ref[:,1])
    if not np.isfinite(err).all():raise ValueError('Invalid estimates')
    joint=(err<=5.)&same
    last=np.r_[True,joint[:-1]]
    xy_prev=np.r_[False,err[:-1]>5.]
    transition=np.diff(y[:,3])!=0
    missed=same & (err>5.)
    rows={}
    for k,mask in {'all':np.ones_like(same),'stable':~transition,'change':transition,
                   'seen':seen,'new_pair':~seen,'previous_hit':last,
                   'previous_miss':~last,'after60':y[1:,0]>y[0,0]+60.}.items():
        def n(a):return int((mask&a).sum())
        rows[k]=Counter(marks=int(mask.sum()),hit=n(joint),wrong_xy_only=n(missed),
             wrong_floor=n(~same),also_previous_xy_miss=n(missed & xy_prev),
             just_over_5_to_7=n(missed & (err<=7.)),over_7_to_15=n(missed & (err>7.) & (err<=15.)),
             over_15=n(missed & (err>15.)),same_level_raw_hit=n(same & (uncapped<=5.)),
             could_gain_before_cap=n(missed & (uncapped<=5.)),could_lose_before_cap=n(joint & (uncapped>5.)),
             could_gain_before_screen=n(missed & (without_screen<=5.)),
             could_lose_before_screen=n(joint & (without_screen>5.)))
    return job[0],rows


def lock():
    return {k:checksum(ROOT/k) for k in ('walking_signal/residual.py','walking_signal/factor.json',
                                      'walking_signal/factor_lock.json')}


if __name__=='__main__':
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,jobs))
    final=json.loads((HERE/'factor.json').read_text('utf8'))['scores']
    result={}
    for venue in ('all',*YEARS):
        sel=[row for yr,row in rows if venue in (yr,'all')]
        total={g:{k:sum(a[g][k] for a in sel) for k in sel[0][g]} for g in sel[0]}
        assert total['all']['hit']==final[venue]['floor_input']['pass5']
        assert total['all']['wrong_xy_only']==final[venue]['floor_input']['wrong_xy_only']
        result[venue]=total
    print(result['all']['all'])
    verify(HERE/'residual.json',dict(stats=result,hashes=lock()))
