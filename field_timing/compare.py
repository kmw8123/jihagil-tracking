"""Evaluate the high-confidence rule after both prior radio controllers."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420.advantage import decide,render
from aihub71420.timing import read as timing,load as cached
from stride_field.merge import display
from stride_field.replay import previous,summary,motion,score_walk,pm,get,manifest
from .train import OUT,HERE,read,verified,hashfile
from .evidence import evidence
from .audit import setup,file,prediction
from .steer import render as direct
from .rejoin import adjust


def methods(w,data):
    a,active,_=evidence(w,data)
    s=w['route']
    unfiltered=direct(w,s,a,active,{},'fixed')[0]
    return dict(baseline=s,fixed=unfiltered,zone=adjust(w,s,a,active,False),
                release=adjust(w,s,a,active,True))


def source():
    return {k:hashfile(HERE/(k+'.py')) for k in ('rejoin','compare','steer','evidence')}


def main():
    _,p=setup()
    sig=manifest()
    files=read('views')
    members=previous()[1]
    c=timing('timing')
    repro=read('evaluation')
    result={'code':source(),'modes':{}}
    for key in (*pm.MODES,'full_fast'):
        mode='full' if key=='full_fast' else key
        smooth={}
        tables=[]
        for job in pm.jobs():
            d=get(job,sig)
            data=prediction(job,p)
            w=verified(file(job,mode),files)
            if key=='full_fast':
                sample=cached(job,mode,c)
                w['screen']=render(sample['screen'],*decide(sample,members),'balanced')
                w['route']=display(w,evidence(w,data)[0])
            views=methods(w,data)
            for name,q in views.items():
                smooth.setdefault(name,[]).append(motion(w,q))
            tables.append(score_walk(job,d,views))
        s=summary(tables)
        if key!='full_fast' and any(s[k]!=repro['modes'][mode]['scores'][k] for k in ['baseline','fixed']):
            raise ValueError('Non-equivalent control')
        totals={}
        for name,r in s.items():
            versions=smooth[name]
            total=sum(versions[1:],versions[0].copy())
            total['ratio']=round(total.pop('distance')/total.pop('imu'),6)
            totals[name]=total
            print(key,name,r['pass3'],r['pass5'],r['changes_joint'],r['p90_m'],total['reverse'],
                  total['reverse_2s'],r['vs_baseline']['5m']['gain'],r['vs_baseline']['5m']['loss'],flush=True)
        result['modes'][key]=dict(scores=s,motion=totals,
            hands=summary([r for r in tables if r[0][0] in ('2018','2019')]))
    if result['code']!=source():
        raise ValueError('Sources changed')
    (OUT/'compare.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
