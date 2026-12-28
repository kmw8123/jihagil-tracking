"""Post-hoc geometry and barometer sensitivity. AS4 development only, no model."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ..benchmarks import as4 as base
from ..benchmarks.height_rate import pressure
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'grade.json'
SHIFTS = (-2,-1,0,1,2)
require = base.require


def stamp():
    source = ('grade.py','../benchmarks/as4.py','../benchmarks/height_rate.py',
              '../benchmarks/ablate.py','../../perfloc_source/height.py',
              '../../perfloc_source/sensors.py','../../perfloc_source/inspect_development.py',
              '../../perfloc_source/reference.py')
    return {name:base.digest(HERE/name) for name in source}


def read_survey(z):
    header,*rows=list(base.csv.reader(base.StringIO(z.read(base.INDEX).decode('utf-8-sig'))))
    require(header[-3:]==base.HEADERS and len(rows)==183 and
            all(i==int(r[0]) for i,r in enumerate(rows)),'Survey structure changed')
    points=np.array([r[-3:] for r in rows],float)
    require(np.isfinite(points).all(),'Unexpected nonfinite position')
    return points


def edge(xyz,part):
    i,j,_=part
    return tuple(sorted((tuple(xyz[i]),tuple(xyz[j]))))


def partition(xyz,parts):
    stairs=[p for p in parts if p[2]!='landing']
    landing=[p for p in parts if p[2]=='landing']
    key=edge(xyz,stairs[0])
    return dict(later=stairs[1:],other_edges=[p for p in stairs[1:] if edge(xyz,p)!=key],
                landing=landing)


def dimensions(xyz,parts):
    start,end,_=zip(*parts,strict=True)
    vector=xyz[list(end)]-xyz[list(start)]
    return np.linalg.norm(vector[:,:2],axis=1),vector[:,2]


def f(x):
    return round(float(x),7)


def limits(v):
    return [f(t) for t in np.quantile(v,[0,.5,1])]


def errors(v):
    x=np.asarray(v)
    require(np.isfinite(x).all() and np.all(x>=0),'Non-finite or negative absolute error')
    if not len(x):
        return None
    return dict(mean=f(x.mean()),median=f(np.median(x)),p95=f(np.percentile(x,95)),
                maximum=f(x.max()))


def profiles(xyz,stairs):
    require(all(j-i==3 for i,j,_ in stairs),'Expected three measured pairs per flight')
    vectors=np.stack([np.diff(xyz[i:j+1],axis=0) for i,j,_ in stairs])
    heights=np.abs(vectors[:,:,2])
    require((heights>=base.STAIR).all(),'Insufficient height for a slope ratio')
    ratios=np.linalg.norm(vectors[:,:,:2],axis=2)/heights
    first,middle,last=ratios.T
    return dict(n=len(stairs),first=limits(first),middle=limits(middle),last=limits(last),
                outer_mean_minus_middle=limits(.5*(first+last)-middle),
                both_outer_larger=int(sum((first>middle)&(last>middle))))


def geometry(xyz,parts):
    require(parts[0][2]=='up','Unexpected starting point')
    start,dy=dimensions(xyz,parts[:1])
    r0=float(start[0]/abs(dy[0]))
    stairs=[p for p in parts if p[2]!='landing']
    keys=Counter(edge(xyz,p) for p in stairs)
    results=dict(first_ratio=f(r0),angle_deg=f(np.degrees(np.arctan(1/r0))),
        unique_edges=len(keys),first_occurrences=keys[edge(xyz,parts[0])],
        profile=profiles(xyz,stairs))
    subsets=partition(xyz,parts)
    for key in ('later','other_edges'):
        q=subsets[key]
        run,rise=dimensions(xyz,q)
        h=np.abs(rise)
        ratio=run/h
        results[key]=dict(n=len(q),unique_edges=len({edge(xyz,p) for p in q}),
            ratio=limits(ratio),relative_to_first_pct=errors(100*np.abs(ratio/r0-1)),
            projection_error_m=errors(np.abs(h*r0-run)),profile=profiles(xyz,q))
    return r0,subsets,results


def medians(t,p,stop):
    require(t.shape==p.shape and np.all(np.diff(t)>=0),'Non-monotone input')
    valid=(t>=0)&(t<=stop)&(p>=250)&(p<=1150)
    q=p[valid]
    ends=np.searchsorted(t[valid],np.arange(500,stop+1,500),side='right')
    y=np.full(len(ends),np.nan)
    for k,(i,j) in enumerate(zip(np.r_[0,ends[:-1]],ends,strict=True)):
        if j>i:
            y[k]=np.median(q[i:j])
    return y


def lookup(values,query_ms,stop):
    ix=query_ms//500-1
    valid=(query_ms<=stop)&(ix>=0)&(ix<len(values))
    selected=np.full(len(ix),np.nan)
    selected[valid]=values[ix[valid]]
    return selected


def estimate(values,ms,parts,shift):
    start,end,_=zip(*parts,strict=True)
    a=lookup(values,ms[list(start)]+1000*shift,ms[-1])
    b=lookup(values,ms[list(end)]+1000*shift,ms[-1])
    return 8434.5*np.log(a/b)


def summarize(run,rise,d,r0,flat):
    have=np.isfinite(d)
    n=len(d)
    out=dict(total=n,observed=int(sum(have)),missing=int(sum(~have)),
             height_abs_m=errors(np.abs(d[have]-rise[have])))
    if flat:
        out.update(over_04m=int(sum(abs(d[have])>.4)),
                   implied_run_m=errors(abs(d[have])*r0))
    else:
        require((np.abs(rise)>=base.STAIR).all(),'Expected a stair')
        defined=have&(d!=0)
        err=np.abs(np.abs(d[have])*r0-run[have])
        ratio_error=np.abs(run[defined]/np.abs(d[defined])-run[defined]/np.abs(rise[defined]))
        out.update(direction_match=int(sum(d[have]*rise[have]>0)),
            abs_height_at_least_15m=int(sum(np.abs(d[have])>=1.5)),
            projection_abs_m=errors(err),within3=int(sum(err<=3)),
            ratio_count=int(sum(defined)),zero_height=int(sum(have&~defined)),
            ratio_abs=errors(ratio_error))
    return out


def calculate(z,xyz,r0,subsets):
    devices={}
    onboard=[]
    for (task,model),entry in sorted(base.index(z).items()):
        if task!='AS4':
            continue
        name=entry.filename.replace('_Sensors_','_Dots_')
        with z.open(name) as f:
            labels=np.array(list(base.dot_reader(f)),np.int64)
        require(np.array_equal(labels[:,0],np.arange(len(xyz))),'Marker mismatch')
        ms=labels[:,1]-labels[0,1]
        require(np.all(np.diff(ms)>0),'Non-increasing marks')
        t,p=pressure(z.read(entry),labels[0,1])
        values=medians(t,p,ms[-1])
        available=int(sum(np.isfinite(values)))
        row=dict(bins=len(values),available=available)
        if available:
            onboard.append(model)
        device={}
        for shift in SHIFTS:
            device[shift]={k:estimate(values,ms,q,shift) for k,q in subsets.items()}
        devices[model]=row,device
        print(model,available,'/',len(values),'pressure bins',flush=True)
    require(len(devices)==4 and len(onboard)==3,'Coverage changed')
    out={}
    for key,names in [('all',list(devices)),('barometers',onboard)]+[(k,[k]) for k in devices]:
        out[key]={}
        for group,parts in subsets.items():
            run,rise=dimensions(xyz,parts)
            out[key][group]={}
            for shift in SHIFTS:
                values=np.concatenate([devices[n][1][shift][group] for n in names])
                out[key][group][str(shift)]=summarize(
                    np.tile(run,len(names)),np.tile(rise,len(names)),values,r0,group=='landing')
    return dict(coverage={k:row for k,(row,_) in devices.items()},groups=out)


def evaluate():
    pin=stamp()
    with base.reference.archive(offline=True) as z:
        xyz=read_survey(z)
        parts=base.groups(xyz)
        require(Counter((k,j-i) for i,j,k in parts)==
                {('up',3):24,('down',3):24,('landing',1):38},'Unexpected flight count')
        ratio,subsets,geom=geometry(xyz,parts)
        require([len(subsets[k]) for k in ('later','other_edges','landing')]==[47,44,38],
                'Unexpected repeated geometry')
        obs=calculate(z,xyz,ratio,subsets)
    require(pin==stamp(),'Source changed')
    return dict(archive_sha256=base.reference.SPEC[1],source_sha256_lf=pin,
                reused_development=True,independent_test=False,field_verified=False,
                model_evaluation=False,walks=1,shift_seconds=list(SHIFTS),
                geometry=geom,**obs)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--save',action='store_true')
    args=cli.parse_args()
    report=evaluate()
    require(not OUTPUT.is_symlink(),'Unexpected output path')
    if args.save and not OUTPUT.exists():
        with OUTPUT.open('x',encoding='utf8',newline='\n') as file:
            json.dump(report,file,allow_nan=False,indent=2)
            file.write('\n')
    else:
        require(report==json.loads(OUTPUT.read_text('utf8')),'Different aggregates')
    print('Verified AS4 post-hoc geometry and pressure timing checks')
