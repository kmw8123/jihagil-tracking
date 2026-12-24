"""Train proxy vs development baseline. Do not fit or change any of the models."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from path_align import cache,fit,model,read,SITES
from radio_gate import prepare
from .stats import freeze,grade,validate,check

HERE=Path(__file__).resolve().parent
REPORT=HERE/'aggregate.json'
YEARS=('2018','2019','2020','2022','2025')
CONDITIONS=(('research','research'),('phone','none'))


def version():
    keys=('PLAN.md audit.py stats.py ../path_align/cache.py ../path_align/fit.py '
          '../path_align/model.py ../path_align/evaluate.py ../path_align/fit.json '
          '../path_align/train-phone.json ../path_align/train-research.json '
          '../path_align/dev-research.json ../path_align/dev-none.json '
          '../path_align/result-none.json ../path_align/result-research.json '
          '../radio_gate/prepare.py ../radio_gate/receiver.py ../history_rank/survey.py '
          '../survey_mix/survey.py ../future_risk/held.py ../tracking/train.py '
          '../tracking/evaluate.py ../route_transfer/evaluate.py')
    return {k:sha256((HERE/k).read_bytes()).hexdigest() for k in keys.split()}


def streams(mode,training):
    check(tuple(SITES)==YEARS and mode in (('research','phone') if training else ('research','none')),
          'Unknown condition')
    if training:
        sv=fit.sv
        key=sv.ready() if mode=='research' else sv.sv.ready()['files']
        for s,i,w in cache.walks(mode,True):
            data=sv.load(s,i,key) if mode=='research' else sv.sv.load(s,i,key)
            for f in ('t','v'):
                np.testing.assert_array_equal(w[f],data[f])
            a=dict(s=data[mode+'_s'],z=data[mode+'_z'],score=data[mode+'_q'])
            yield s,i,w,a
    else:
        for (s,i,w),(site,j,a,_,base,origin,pulse) in zip(
                cache.walks(mode,False),prepare.inputs(mode),strict=True):
            check((s,i)==(site,j) and not {'marks','truth','z','POSI'}&set(w),'Leaked reference')
            for name,x in [('t',a['t']),('v',a['v']),('base',base),('origin',origin),('pulse',pulse)]:
                np.testing.assert_array_equal(w[name],x)
            yield s,i,w,{k:a[k] for k in ('s','z','score')}


def collect(mode,training):
    predictions={}
    archive={}
    for s,i,w,a in streams(mode,training):
        check(s in YEARS and (s,i) not in predictions,'Unknown or duplicate walk')
        # The training container also holds markers. Only these six keys enter features.
        signal={k:w[k] for k in ('t','v','base','p','info','pulse')}
        if mode in ('none','phone'):
            check(not signal['pulse'].any(),'Radio in disabled arm')
        def predict(n):
            d=model.features(*fit.args(signal,a,n))
            return freeze(signal['t'][:n],signal['v'][:n],d)
        n=len(signal['t'])
        series=predict(n)
        if i==0:
            prefix=predict(n//2)
            for full,early in zip(series,prefix,strict=True):
                np.testing.assert_array_equal(full[:n//2],early)
        predictions[s,i]=series
        archive[s,i]=(w['marks'],w['truth']) if training else w['origin']
    ticks=sum(len(r.t) for r in predictions.values())
    check((len(predictions),ticks)==((311,139021) if training else (63,56533)),'Incomplete records')
    print('Frozen',mode,'train' if training else 'development',len(predictions),ticks,flush=True)
    return predictions,archive


def summarize(mode,training,records,reference):
    from radio_gate.evaluate import ev
    from tracking.train import xy
    groups={s:Counter() for s in YEARS}
    for key,series in records.items():
        s,i=key
        check(s in YEARS and 0<=i<(fit.sv.rt.p.N[s] if training else
              prepare.schedules.infer.rec.N[s]),'Restricted records')
        if training:
            marks,truth=reference[key]
        else:
            marks=ev.truth(s,i)[1:]
            loc=xy(marks,reference[key])
            truth=loc[:,0]+1j*loc[:,1]
        groups[s].update(grade(series,marks[:,0],marks[:,3],truth))
    all_marks=Counter()
    other=Counter()
    held=read('fit')
    for s,stats in groups.items():
        validate(stats)
        all_marks.update(stats)
        if s!='2022':
            other.update(stats)
        if training:
            old=held['folds'][mode][s][str(model.HOLD)]
            check(all(stats[k]==old[k] for k in ('walks','marks','pass3','pass5')),'Training proxy drift')
    validate(all_marks)
    validate(other)
    if training:
        check((all_marks['marks'],all_marks['same'])==(4032,3958),'Training coverage')
    else:
        dev=read('result-'+mode)
        old=dev['groups']['all']['scores']['previous']
        check(all(all_marks[k]==old[k] for k in ('pass3','pass5','missing')) and
              all_marks['marks']==old['references']==691 and all_marks['same']==old['floor_count'],
              'Development baseline drift')
        c=dev['diagnosis']['all']
        check(all(c[k]==all_marks[k] for k in ('same_wrong','grid','both','align','extra')) and
              c['available']==all_marks['any_candidate'],'Different candidate set')
    keys=('marks','pass5','same_wrong','over_15','any_candidate','eligible','paired',
          'after_miss_30','repeat_30','parallel_30')
    for k,d in [('all',all_marks),('2022',groups['2022'])]:
        print(mode,'train' if training else 'dev',k,*(d[x] for x in keys),flush=True)
    return dict(all=all_marks,without_2022=other,sites=groups)


def rates(fit_group,dev_group):
    a,b=fit_group['all'],dev_group['all']
    result={}
    for k in ('pass5','same_wrong','over_15','any_candidate','eligible','paired','win_with_paired_false'):
        mixed=sum(dev_group['sites'][s]['marks']/b['marks']*fit_group['sites'][s][k]/
                  fit_group['sites'][s]['marks'] for s in YEARS)
        result[k]=dict(train=round(100*a[k]/a['marks'],3),development=round(100*b[k]/b['marks'],3),
                       train_at_development_weights=round(100*mixed,3))
    return result


def main():
    src=version()
    # Freeze both train and both dev streams before grading any condition.
    rows={(mode,training):collect(mode,training) for tr,d in CONDITIONS
          for mode,training in ((tr,True),(d,False))}
    values={}
    for tr,d in CONDITIONS:
        train=summarize(tr,True,*rows.pop((tr,True)))
        dev=summarize(d,False,*rows.pop((d,False)))
        values[tr+'_'+d]=dict(train=train,development=dev,
                              percent_all_marks=rates(train,dev))
    check(src==version(),'Sources changed during run')
    doc=dict(source=src,prefix_checks=20,comparisons=values)
    if REPORT.exists():
        check(json.loads(REPORT.read_text('utf8'))==doc,'Aggregate changed')
    else:
        with REPORT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
