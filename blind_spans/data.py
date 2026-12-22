"""External train-only loader and sparse marker omission. Labels stay in memory."""
from pathlib import Path
from collections import Counter
import json
import os
import numpy as np

from .model import span,motion

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
YEARS={'2018':22,'2019':50,'2020':78,'2022':89,'2025':72}


def job(year,i):
    if year not in YEARS or type(i)!=int or not 0<=i<YEARS[year]:
        raise ValueError('Only known training walks')
    return year,'train',i


def read(y,i,external,net):
    from signal_match.train import source
    from signal_match.motion import motion_file
    from tracking.motion import encode
    from vertical_stride.guard import apply_guard
    from vertical_stride.stream import load_config
    from route_lattice.supplement import interior
    from tracking.train import xy
    key=job(y,i)
    with np.load(source(key),allow_pickle=False) as f:
        marks=f['POSI']
        raw={k:f[k] for k in ['ACCE','GYRO','PRES','GNSS']}
        if y=='2018':rot=f['AHRS']
    if y!='2018':
        with np.load(external/y/'ahrs'/f'train-{i:03}.npz',allow_pickle=False) as f:
            rot=f['a']
    start=marks[0,0]
    o=encode(raw,start)
    d=motion(o,raw,rot,start,net)
    # The previous pipeline is a reference branch only. Do not use these inputs in new gates.
    with np.load(motion_file(y,i),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['t'],o['t'])
        np.testing.assert_array_equal(f['start'],marks[0])
        d['legacy']=apply_guard(o,f['v'],*load_config())
        d['prior']=f['prior']
        oldxy=xy(marks,f['origin'])
    # The earlier survey is used here exclusively as an aggregate consistency check.
    idx,_,intervals=interior(o['t'],d['legacy'],d['prior'],marks[:,0],
                            oldxy[:,0]+1j*oldxy[:,1],marks[:,3])
    ref=xy(marks,marks[0,1:3])
    return d,marks[:,0],ref[:,0]+1j*ref[:,1],marks[:,3],dict(intervals=intervals,weak=len(idx))


def coverage(d, ts, z, levels, summary):
    for j in range(len(ts)-1):
        dt=ts[j+1]-ts[j]
        if dt<24.:continue
        summary['at_least_24']+=1
        if levels[j]!=levels[j+1]:continue
        summary['same']+=1
        if dt<=90.:summary['same_24_90']+=1
        p=span(d,ts[j],ts[j+1],z[j],z[j+1],levels[j])
        pick=np.flatnonzero(p['inner'])[::8]
        for name,m in p['gates'].items():
            support=int(m[pick].sum())
            summary[name+'_weak']+=support
            summary[name+'_spans']+=int(support>0)
            if dt<=45.:
                summary[name+'_short_weak']+=support
                summary[name+'_short_spans']+=int(support>0)


def omitted(d, ts, z, levels):
    for j in range(1,len(ts)-1):
        # The middle level cannot be tested for eligibility. Even a wrong floor counts.
        a,b=j-1,j+1
        if levels[a]!=levels[b]:continue
        q=span(d,ts[a],ts[b],z[a],z[b],levels[a])
        # The hidden measurement first enters here, after building every tick.
        i=d['t'].searchsorted(ts[j],side='right')-1
        k=i-q['i'][0]
        if k<0 or k>=len(q['i']) or ts[j]-d['t'][i]>.501:raise ValueError('Invalid clock')
        vals=dict(seconds=q['span_s'],meters=q['span_m'],center=bool(q['inner'][k]),
                  away=min(abs(z[j]-z[a]),abs(z[j]-z[b]))>5.,
                  pressure=q['known_pressure'],straightness=q['efficiency'],usable=q['available'],
                  good_floor=bool(levels[j]==levels[a]),baro_ok=q['baro_ok'])
        for name,mask in q['gates'].items():
            vals['use_'+name]=bool(mask[k])
        for name,path in q['paths'].items():
            vals['err_'+name]=float(abs(path[k]-z[j]))
        yield vals


def collect():
    from .learn import pack,train,apply
    from tracking.source import LOCAL
    import hashlib
    if not os.environ.get('JIHAGIL_DATA') or Path(LOCAL).resolve().is_relative_to(ROOT):
        raise ValueError('External cache only')
    file=ROOT/'indoor24/speed.npz'
    expected=json.loads((file.parent/'fit.json').read_text('utf8'))['sha']
    if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:raise ValueError('Speed model mismatch')
    with np.load(file,allow_pickle=False) as f:net=dict(f)
    legacy=json.loads((ROOT/'route_lattice/supplement.json').read_text('utf8'))['sites']
    rows=[]
    audits={}
    records={}
    by_site={}
    models={}
    for yr,n in YEARS.items():
        records[yr]=[]
        by_site[yr]=[]
        count=Counter()
        verify=Counter()
        for i in range(n):
            d,ts,z,levels,old=read(yr,i,LOCAL,net)
            if not (np.diff(ts)>0).all():raise ValueError('Training ordering')
            count['walks']+=1
            count['adjacent']+=len(ts)-1
            count['triples']+=len(ts)-2
            count['triples_same']+=int((levels[2:]==levels[:-2]).sum())
            verify.update(old)
            records[yr].append((d,ts,z,levels))
            by_site[yr].extend(pack(d,ts,z,levels))
        if any(verify[k]!=legacy[yr][k] for k in verify):
            raise ValueError('Reference counts changed')
        audits[yr]=count
        print(yr,'training cache checked',flush=True)
    for yr in YEARS:
        net,models[yr]=train(by_site,yr)
        for i,(o,ts,z,levels) in enumerate(records[yr]):
            d=apply(o,net)
            coverage(d,ts,z,levels,audits[yr])
            rows.extend(dict(yr=yr,walk=i,**x) for x in omitted(d,ts,z,levels))
        audits[yr]=dict(audits[yr])
        print(yr,len(rows),audits[yr]['legacy_spans'],audits[yr]['strict_spans'],flush=True)
    audits['all']=dict(sum(map(Counter,audits.values()),Counter()))
    return {k:np.array([r[k] for r in rows]) for k in rows[0]},audits,models
