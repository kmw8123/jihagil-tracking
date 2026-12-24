"""Uncorrected displacement, shared magnetic filter, and archived pre-grid positions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from field_timing import proxy
from signal_match import baseline
from gap_control import prepare as gp
from stride_field import records as sr
from reception_path import replay as rp
from history_rank import survey
from tracking.train import xy
from .stats import check,grade,group,trajectory

HERE=Path(__file__).resolve().parent
REPORT=HERE/'aggregate.json'
YEARS=('2018','2019','2020','2022','2025')
SPLITS=('validation','train')


def version():
    keys=('audit.py stats.py PLAN.md ../signal_match/motion.py ../signal_match/baseline.py '
          '../step_vector/run.py ../vertical_stride/fit.py ../vertical_stride/guard.py '
          '../vertical_stride/stream.py ../vertical_stride/guard.json ../stride_field/records.py '
          '../field_timing/proxy.py ../motion_bank/prepare.py ../gap_control/prepare.py '
          '../slot_signal/validate.py ../corridor_bank/prepare.py ../signal_path/prepare.py '
          '../causal_audit/isolated.py ../corridor_bank/controller.py ../walking_signal/screen.py '
          '../radio_shadow/streams.py ../reception_path/replay.py ../reception_path/screens.json '
          '../history_rank/survey.py ../history_rank/survey.json ../wall_field/control.py '
          '../fix_trust/validate.py ../tracking/train.py ../route_transfer/evaluate.py ../signal_sequence/prepare.py')
    return {k:sha256((HERE/k).read_bytes()).hexdigest() for k in keys.split()}


def count(year,split):
    check(year in YEARS and split in SPLITS,'Restricted comparison')
    return sr.N[year] if split=='train' else rp.infer.rec.N[year]


def read(path,keys):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in keys.split()}


def common(d,n):
    q=dict(start=d['start'],ref=d['ref'],t=d['t'][:n],v=d['active'][:n],prior=d['prior'][:n])
    goal=proxy.isolated(q,d['pts'],d['p'][:n])
    return proxy.smooth(q,proxy.steer(q,goal,'adaptive'))


def record(job,train_index,dev_index):
    year,split,i=job
    check(type(i) is int and 0<=i<count(year,split),'Out of range')
    keys='t start ref origin v prior active'
    if split=='train':
        d=read(sr.path(job),keys)
        d['filtered']=d['prior']
        grid=read(proxy.cache(*job),'pts_field field')
        d.update(pts=grid['pts_field'],p=grid['field'])
        fn=survey.file(year,i)
        check(survey.digest(fn)==train_index[fn.name],'Changed prior')
        a=read(fn,'t v phone_s')
        screen=a['phone_s']
    else:
        d=read(gp.cache(job,'none'),keys+' pts p delta radio take')
        check(not d['radio'].any() and not d['take'].any(),'Receiver active')
        np.testing.assert_array_equal(d['active'],d['delta'])
        m=read(baseline.path(job),'t v plain')
        for key in ('t','v'):
            np.testing.assert_array_equal(d[key],m[key])
        filtered=read(gp.dest(job),'plain')
        check(np.array_equal(d['prior'],filtered['plain'],equal_nan=True),'GPS guard stage')
        d['filtered']=d['prior']
        d['prior']=m['plain']
        fn=rp.path(year,i)
        check(rp.digest(fn)==dev_index[fn.name],'Changed prior')
        a=read(fn,'t none_v none')
        screen=a['none']
        a['v']=a['none_v']
    np.testing.assert_array_equal(a['t'],d['t'])
    np.testing.assert_array_equal(a['v'],d['active'])
    return d,screen


def freeze():
    train=survey.ready()
    dev=rp.ready()
    config=sr.load_config()
    records={}
    counts={}
    for split in SPLITS:
        tally=Counter()
        for year in YEARS:
            for i in range(count(year,split)):
                key=year,split,i
                d,pre=record(key,train['files'],dev)
                t=d['t']
                n=len(t)
                obs=sr.inertial(key,d)
                rebuilt=sr.apply_guard(obs,d['v'],*config)
                np.testing.assert_allclose(rebuilt,d['active'],rtol=0.,atol=1.e-8)
                shared=common(d,n)
                if split=='train':
                    np.testing.assert_allclose(shared,pre,rtol=0.,atol=1.e-7)
                if i==0:
                    cut=n//2
                    np.testing.assert_allclose(common(d,cut),shared[:cut],rtol=0.,atol=1.e-7)
                    tally.update(prefix=1)
                paths=dict(raw=trajectory(d['v']),active=trajectory(d['active']))
                records[key]=(t,d['prior'],shared,pre,paths,d['origin'],complex(d['ref'].item()),d['filtered'])
                tally.update(walks=1,ticks=n,guard_changed=int((abs(d['active']-d['v'])>1.e-8).sum()),
                             exact=int((rebuilt==d['active']).sum()))
            print('Computed',split,year,tally['walks'],flush=True)
        check((tally['walks'],tally['ticks'])==((311,139021) if split=='train' else
              (63,56533)),'Incomplete split')
        counts[split]=tally
    check(train==survey.ready() and dev==rp.ready(),'Changed inputs')
    return records,counts,train['training']


def score(records):
    from route_transfer.evaluate import truth
    files=rp.p.ready()
    reports={}
    for split in SPLITS:
        results={s:[] for s in YEARS}
        for year in YEARS:
            for i in range(count(year,split)):
                job=year,split,i
                t,base,shared,pre,paths,origin,ref,filtered=records[job]
                if split=='train':
                    p=rp.p.path(job)
                    check(rp.p.hashfile(p)==files[p.name],'Changed measurements')
                    marks=read(p,'mark')['mark']
                else:
                    marks=truth(year,i)
                loc=xy(marks,origin)
                points=loc[:,0]+1j*loc[:,1]
                results[year].append(grade(t,base,shared,pre,paths,marks,points,ref,filtered))
        whole=group([r for rs in results.values() for r in rs],True)
        check(whole['marks']==(4032 if split=='train' else 691),'Lost markers')
        sites={s:group(rows,False) for s,rows in results.items()}
        reports[split]=dict(all=whole,sites=sites)
        print(split,whole['active'],whole['baseline'],whole['common'],whole['actual'],flush=True)
    return reports


def main():
    src=version()
    records,counts,training=freeze()
    result=score(records)
    check(src==version(),'Code changed')
    report=dict(source=src,counts=counts,training_digest=training,results=result)
    if REPORT.exists():
        check(report==json.loads(REPORT.read_text('utf8')),'Aggregate mismatch')
    else:
        with REPORT.open('x',encoding='utf8',newline='\n') as out:
            json.dump(report,out,indent=2,allow_nan=False)
            out.write('\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
