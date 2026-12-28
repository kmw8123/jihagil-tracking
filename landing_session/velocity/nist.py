"""AS4 stairs and AS5 elevator development replay. No independent test data."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess

from ..benchmarks import as4 as a
from ..benchmarks.ablate import select
from ..benchmarks.height_rate import pressure
from graph_walker.fetch import ROOT as PACE_DIR
import numpy as np

HERE=Path(__file__).resolve().parent
REFERENCE=a.HERE/'summary.json'
PACE=PACE_DIR/'stride-ffp1-wu-v1.bin'
OUTPUT=HERE/'nist.json'
TASKS=('AS4','AS5')
require=a.require


def observed(raw,origin):
    """Combine two monotone receipt streams, retaining equal-time duplicates."""
    body,count=select(raw,origin)
    t,p=pressure(raw,origin)
    valid=(p>=250)&(p<=1150)
    count.update(pressure=int(valid.sum()),invalidPressure=int((~valid).sum()))
    base=np.frombuffer(body,dtype='<f8').reshape(-1,5)
    require(np.all(np.diff(base[:,0])>=0),'Invalid inertial times')
    t=t[valid]
    data=np.zeros((len(base)+len(t),5),dtype='<f8')
    baro=np.zeros(len(data),bool)
    baro[np.searchsorted(base[:,0],t,side='right')+np.arange(len(t))]=True
    data[baro,:3]=np.column_stack((t,np.full(len(t),6),p[valid]))
    data[~baro]=base
    require(np.all(np.diff(data[:,0])>=0),'Stream ordering changed')
    return data.tobytes(),count


def forecast(z,pace,model):
    cases={}
    stamp=hashlib.sha256()
    for (task,device),entry in sorted(a.index(z).items()):
        if task not in TASKS:
            continue
        name=entry.filename.replace('_Sensors_','_Dots_')
        with z.open(name) as f:
            origin=next(a.dot_reader(f))[1]
        raw,samples=observed(z.read(entry),origin)
        cmd=['node','--single-threaded',str(HERE/'nist.mjs'),str(pace)]
        if model:
            cmd.append(str(model))
        buf=subprocess.run(cmd,input=raw,stdout=subprocess.PIPE,check=True).stdout
        stamp.update(hashlib.sha256(buf).digest())
        frames=json.loads(buf)
        packets=tuple(zip(*frames,strict=True))
        require(len(packets)==(2 if model else 1),'Missing predictions')
        if not samples['pressure'] and model:
            require(packets[0]==packets[1],'Missing-pressure fallback changed')
        cases[task,device]=(name,origin,packets,samples)
        print(task,device,'frames',len(frames),'barometer',samples['pressure'],flush=True)
    require(len(cases)==8,'Incomplete walk coverage')
    return cases,stamp.hexdigest()


def groups(xyz,task):
    if task=='AS4':
        parts=a.groups(xyz)
        require(Counter((k,j-i) for i,j,k in parts)==
                {('up',3):24,('down',3):24,('landing',1):38},'AS4 grouping changed')
        return parts
    require(task=='AS5','Unsupported source')
    parts=[]
    for i,dh in enumerate(np.diff(xyz[:,2])):
        require(abs(dh)>=2.5 or abs(dh)<=.4,'AS5 height gap ambiguous')
        parts.append((i,i+1,'vertical' if abs(dh)>=2.5 else 'flat'))
    require(Counter(r[2] for r in parts)=={'vertical':6,'flat':12},'AS5 grouping changed')
    return parts


def intervals(xyz,ms,packets,parts):
    require(ms[0]==0 and np.all(np.diff(ms)>0),'Invalid reference clock')
    n=int(ms[-1]//500)
    out=list(packets[:n])
    out.extend([(0.,0.,'missing')]*(n-len(out)))
    delta=np.array([r[:2] for r in out],float).reshape(-1,2)
    states=np.array([r[2] for r in out])
    require(np.isfinite(delta).all() and set(states)<={'moving','missing','stopped'},
            'Invalid model output')
    require(np.all(delta[states!='moving']==0),'Unexpected motion during stop or gap')
    rows=[]
    for i,j,kind in parts:
        left,right=int(ms[i]//500),int(ms[j]//500)
        require(right>left,'Empty mark span')
        step=delta[left:right]
        state=states[left:right]
        distance=np.linalg.norm(step,axis=1).sum()
        net=np.linalg.norm(step.sum(axis=0))
        chord=np.linalg.norm(xyz[j,:2]-xyz[i,:2])
        rows.append(dict(kind=kind,ticks=right-left,moving=int(sum(state=='moving')),
             missing=int(sum(state=='missing')),horizontal=chord,path=distance,net=net))
    require(sum(r['ticks'] for r in rows)==n,'Incomplete partition')
    return rows


def array(rows,name):
    return np.array([r[name] for r in rows])


def f(x):
    return round(float(x),5)


def error(rows,key):
    p=array(rows,key)
    err=p-array(rows,'horizontal')
    ae=np.abs(err)
    observed=array(rows,'missing')==0
    return dict(total_m=f(sum(p)),median_m=f(np.median(p)),bias_m=f(err.mean()),
        median_signed_m=f(np.median(err)),mae_m=f(ae.mean()),median_abs_m=f(np.median(ae)),
        over3=int(sum(ae>3)),over5=int(sum(ae>5)),
        within3_complete=int(sum((ae<=3)&observed)),within5_complete=int(sum((ae<=5)&observed)))


def summary(rows):
    ticks,moving,missing=(int(array(rows,k).sum()) for k in ('ticks','moving','missing'))
    return dict(ticks=ticks,moving=moving,stopped=ticks-moving-missing,missing=missing,
            affected_by_missing=int(sum(array(rows,'missing')>0)),
            path=error(rows,'path'),net=error(rows,'net'))


def paired(rows):
    baseline=rows[0]
    gt=array(baseline,'horizontal')
    obj=dict(n=len(gt),reference_median_m=f(np.median(gt)),reference_sum_m=f(gt.sum()),
             baseline=summary(baseline))
    if len(rows)>1:
        other=rows[1]
        require(np.array_equal(gt,array(other,'horizontal')),'Different scoring targets')
        obj.update(candidate=summary(other),change={})
        for key in ('path','net'):
            old=np.abs(array(baseline,key)-gt)
            new=np.abs(array(other,key)-gt)
            change=new-old
            obj['change'][key]=dict(mae_delta_m=f(change.mean()),
                 mae_relative_pct=f(100*change.mean()/old.mean()) if old.mean()>0 else None,
                 improved=bool(new.mean()<old.mean()),at_most_one_pct_loss=bool(new.mean()<=old.mean()*1.01),
                 better=int(sum(change< -1.e-8)),worse=int(sum(change>1.e-8)),
                 same=int(sum(abs(change)<=1.e-8)))
    return obj


def table(task,rows):
    categories={'AS4':('flights','up','down','landing'),'AS5':('vertical','flat')}[task]
    return {category:paired([[r for r in side if r['kind']==category or
               category=='flights' and r['kind'] in ('up','down')] for side in rows])
            for category in categories}


def labels(z,task,name,origin):
    with z.open(name) as f:
        dots=np.array(list(a.dot_reader(f)),np.int64)
    header,*points=list(a.csv.reader(a.StringIO(z.read(a.INDEX.replace('AS4',task)).decode('utf-8-sig'))))
    require(header[-3:]==a.HEADERS and np.array_equal(dots[:,0],[int(r[0]) for r in points]),
            'Mismatched survey')
    xyz=np.array([r[-3:] for r in points],float)
    require(np.isfinite(xyz).all(),'Non-finite survey')
    return xyz,dots[:,1]-origin


def score(z,cases,reference):
    results={}
    for task in TASKS:
        by={}
        total=None
        for (which,dev),(name,origin,packets,samples) in cases.items():
            if which!=task:
                continue
            if task=='AS4':
                counts={k:samples[k] for k in ('accel','gyro','gravity')}
                full=dict(samples=counts,**a.score(z,name,origin,packets[0]))
                require(full==reference['devices'][dev],'AS4 regression mismatch')
            xyz,ms=labels(z,task,name,origin)
            parts=groups(xyz,task)
            rows=[intervals(xyz,ms,v,parts) for v in packets]
            by[dev]=dict(samples=samples,**table(task,rows))
            if total is None:
                total=[[] for _ in rows]
            for all_rows,addition in zip(total,rows,strict=True):
                all_rows.extend(addition)
        require(len(by)==4,'Incomplete device coverage')
        results[task]=dict(pooled=table(task,total),devices=by)
    return results


def guards(results):
    by={}
    for device,item in results['AS4']['devices'].items():
        lift=results['AS5']['devices'][device]
        if item['samples']['pressure']==0:
            require(lift['samples']['pressure']==0,'Unexpected pressure coverage')
            continue
        by[device]=dict(
            flight_path_improved=item['flights']['change']['path']['improved'],
            landing_net_within_limit=item['landing']['change']['net']['at_most_one_pct_loss'],
            elevator_net_within_limit=lift['vertical']['change']['net']['at_most_one_pct_loss'])
    require(len(by)==3,'Expected three barometer devices')
    return dict(devices=by,all_conditions=all(all(r.values()) for r in by.values()))


def fingerprint(model):
    paths=['nist.py','nist.mjs','PLAN.md','../benchmarks/as4.py','../benchmarks/ablate.py',
           '../benchmarks/height_rate.py','../benchmarks/summary.json',
           '../../perfloc_source/inspect_development.py','../../perfloc_source/reference.py',
           '../../perfloc_source/sensors.py','../../perfloc_source/height.py',
           '../../imu_bridge/live.mjs','../../imu_bridge/input.mjs','../../stride_bridge/live.mjs']
    if model:
        paths.extend(['speed.mjs','fit.json'])
        training=json.loads((HERE/'fit.json').read_text('utf8'))
        require(training['phase']=='train' and training['model']==hashlib.sha256(model.read_bytes()).hexdigest(),
                'Slope weights differ from frozen training run')
        require(all(a.digest(HERE/k)==training['code'][k] for k in ('speed.mjs','PLAN.md')),
                'Changed training plan or inference code')
    return dict(source_sha256_lf={path:a.digest(HERE/path) for path in paths},
       model_sha256=hashlib.sha256(model.read_bytes()).hexdigest() if model else None)


def evaluate(pace,model):
    ref=json.loads(REFERENCE.read_text('utf8'))
    require(hashlib.sha256(pace.read_bytes()).hexdigest()==ref['weights_sha256'] and
            a.reference.SPEC[1]==ref['archive_sha256'],'Different archive or pace weights')
    require(all(a.digest(a.ROOT/p)==v for p,v in ref['source_sha256_lf'].items()),
            'Baseline sources changed')
    pin=fingerprint(model)
    with a.reference.archive(offline=True) as z:
        cases,signature=forecast(z,pace,model)
        results=score(z,cases,ref)
    require(pin==fingerprint(model),'Sources changed during replay')
    return dict(development_walks=2,simultaneous_devices=4,independent_test=False,
          field_verified=False,deployed=False,baseline_reproduced=True,
          nist_guards=guards(results) if model else None,
          archive_sha256=ref['archive_sha256'],pace_sha256=ref['weights_sha256'],
          **pin,prediction_sha256=signature,results=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pace',type=Path,default=PACE)
    parser.add_argument('--baseline',action='store_true')
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    require(not (args.baseline and args.save),'Baseline check is read-only')
    model=None if args.baseline else Path(os.environ['JIHAGIL_DATA'])/'vertical_modes/landing-slope-v1.json'
    report=evaluate(args.pace,model)
    for task,data in report['results'].items():
        for group,row in data['pooled'].items():
            print(task,group,row['n'],*[row[k]['path']['mae_m']
              for k in ('baseline','candidate') if k in row])
    print('AS4 reproduced',report['baseline_reproduced'],flush=True)
    if args.baseline:
        return
    require(not OUTPUT.is_symlink(),'Unexpected output link')
    if args.save and not OUTPUT.exists():
        with OUTPUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        require(json.loads(OUTPUT.read_text('utf8'))==report,'Results differ')


if __name__=='__main__':
    main()
