"""Truncate raw dev sensor arrays before every estimator, not just the final detector."""
from pathlib import Path
import json
import numpy as np
from tracking.motion import encode
from multifloor_heading.track import channels
from floorflow.v3 import infer as floor
from channel_floor.model import fit,predict as radio,validation_obs
from paired.channel import confirm
from fix_trust.validate import (inputs,variants,vector,atlas,assets,locate,xy_options,
                                infer,feats,fuse,weights,stable,dest,predict)
from signal_match.extract import target
from signal_match.features import build
from walking_signal.fit import (YEARS,ROOT,load,checksum,verify,causal)
from walking_signal.validate import asset,predfile,source,likelihood,local,display
from walking_signal.screen import smooth
from signal_match.score import undirected,seq
from signal_match.train import train_fixes,VAL
from .reset import HERE


def slice_before(x,cut):
    return x[x[:,0]<=cut].copy()


def subset(year):
    """Select first development session with an actual starting pressure gap if possible."""
    for j in range(VAL[year]):
        job=year,'validation',j
        s=load(dest(job))
        if year!='2022' or not s['pressure']:return job
    raise ValueError('2022 development cache')


def maxdiff(a,b,tol=1.e-6):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.,equal_nan=True)
    return round(float(np.nanmax(abs(a-b))),9) if np.isfinite(a).any() else 0.


def run(job,model):
    yr=job[0]
    if job[1]!='validation':raise ValueError('Validation only')
    g,links,_,full,s,a=inputs(job)
    past=load(dest(job))
    ref=load(predfile(job))['combined']
    aux=load(target(job))
    with np.load(source(job),allow_pickle=False) as file:
        raw={k:file[k] for k in ('ACCE','GYRO','GNSS','PRES')}
    sensor=load(ROOT/'fix_trust/trust.npz')
    grid=asset(yr,'combined')
    map_index=atlas(yr)
    base=assets(yr)[0]
    yes=dict(past,prior=np.c_[past['plain'][:,:2],past['prior'][:,2]])
    prev=smooth(yes,display(yes,local(yes,grid[1],ref),True))
    fullx,fullok=build(past['t'],raw['ACCE'],aux)['combined']
    out=[]
    for cut in (past['t'][len(past['t'])//3],past['t'][2*len(past['t'])//3]):
        r={k:slice_before(v,cut) for k,v in raw.items()}
        h=slice_before(a,cut)
        truncated={k:slice_before(v,cut) for k,v in aux.items()}
        o=encode(r,s[0])
        d=channels(r,o,s,g,h)
        t=o['t']
        n=len(t)
        if t[-1]>cut or n>=len(past['t']):raise ValueError('Bad cut')
        np.testing.assert_array_equal(t,past['t'][:n])
        d['floor']=floor(r,o,s,g,h)
        np.testing.assert_array_equal(d['floor'],full['floor'][:n])
        np.testing.assert_array_equal(d['gps'],full['gps'][:n])
        alt=variants(o,d,h)[0]['direct']
        v=vector(alt)
        step=maxdiff(v,past['v'][:n])
        gps,i,_=predict(t,d['gps'],v,d['ref'],d['floor'],base,sensor)
        arms=[dict(p,gps=gps) for p in (d,alt)]
        p,q=[locate(z,g,links,s[3],atlas=map_index,**xy_options())[0] for z in arms]
        plain=stable(fuse(p,q,infer(feats(p,q,*arms,g),weights())),t,s[0],d['ref'],v)
        xy=maxdiff(plain,past['plain'][:n])
        levels=plain[:,2].copy()
        if model is not None and not np.isfinite(o['p'][0]):
            stamps,scan=validation_obs(job[2])
            keep=stamps<=cut
            prob=radio(model,(stamps[keep],scan[keep]),t)
            fixed=confirm(d['floor'],g['levels'],prob,.70,32)
            valid=np.isfinite(levels)
            levels[valid]=fixed[valid]
        np.testing.assert_array_equal(levels,past['prior'][:n,2])
        x,ok=build(t,r['ACCE'],truncated)['combined']
        np.testing.assert_array_equal(ok,fullok[:n])
        feat=maxdiff(x,fullx[:n])
        pts,w=likelihood(grid,(causal(x,v,'combined'),ok))
        pr=maxdiff(w,ref[:n])
        state=dict(prior=np.c_[plain[:,:2],levels],v=v,start=s,t=t,ref=np.array(d['ref']))
        out_xy=smooth(state,display(state,local(state,pts,w),True))
        result=maxdiff(out_xy,prev[:n])
        out.append(dict(ticks=n,eligible=int(len(i)),floors=int(np.count_nonzero(np.diff(levels))),
            imu_max=step,base_max=xy,feature_max=feat,prob_max=pr,position_max=result))
    return dict(pressure=bool(past['pressure']),prefixes=out)


def overlap(yr):
    train=[undirected(seq(y)) for y in train_fixes(yr)]
    val=[]
    for i in range(VAL[yr]):
        with np.load(source((yr,'validation',i)),allow_pickle=False) as f:
            val.append(undirected(seq(f['POSI'])))
    return dict(train_records=len(train),train_routes=len(set(train)),validation_records=len(val),
        validation_routes=len(set(val)),common_routes=len(set(train)&set(val)),
        validation_records_on_training_route=sum(x in set(train) for x in val))


def main():
    results={}
    for yr in YEARS:
        model=fit() if yr=='2022' else None
        result=run(subset(yr),model)
        result.update(overlap(yr))
        results[yr]=result
        print(yr,result,flush=True)
    verify(HERE/'prefix.json',results)


if __name__=='__main__':main()
