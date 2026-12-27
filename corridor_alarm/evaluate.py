"""Paired development replay. Never interpret alarms as position fixes."""
from collections import Counter
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from horizon_policy.trial import measure,eligible
from horizon_policy.pace import load
from map_filter import evaluate as mf
from map_filter.evaluate import save,read,stamp,require
from .learn import train,inputs,HERE,MODELS
from .live import checked,ARMS
from .features import cases


def starts(flags):
    return flags & ~np.r_[False,flags[:-1]]


def sampled(t,y,error,prob,steps):
    bad=~(error<=5)
    i,j,ok=cases(t,prob>=0,y,steps)
    p=np.full(len(bad),-1.)
    p[ok]=prob[i[ok]]
    alarms=prob>=.5
    # Preserve per-walk boundaries. Do not treat every error in a run as a new incident.
    flag=p>=.5
    first=starts(bad)
    c=Counter(marks=len(p),unavailable=int(sum(~ok)),failures=int(bad.sum()),
              trueAlerts=int(sum(flag&bad)),falseAlerts=int(sum(flag&~bad)),
              misses=int(sum(~flag&bad)),correctSilence=int(sum(~flag&~bad)),
              firstFailures=int(first.sum()),firstAlerts=int(sum(first&flag)),
              continuingAlerts=int(sum(flag&bad&~first)),alertTicks=int(alarms.sum()),
              alertRuns=int(starts(alarms).sum()),walksAlerted=int(alarms.any()),
              alertWalksWithoutFailure=int(alarms.any() and not bad.any()))
    return c,bad,p


def aggregate(rows):
    count=Counter()
    for c,_,_ in rows:count.update(c)
    y,p=(np.concatenate(a) for a in list(zip(*rows))[1:])
    def ratio(n,d):return round(100*n/d,3) if d else None
    tp,fp=count['trueAlerts'],count['falseAlerts']
    require(count['marks']==len(p)==1034 and count['failures']==30 and count['firstFailures']==12,
            'Reference errors')
    return dict(counts=count,recall=ratio(tp,count['failures']),precision=ratio(tp,tp+fp),
                onsetRecall=ratio(count['firstAlerts'],count['firstFailures']),
                falsePositiveRate=ratio(fp,len(p)-count['failures']),
                averagePrecision=round(float(average_precision_score(y,p)),5),
                auc=round(float(roc_auc_score(y,p)),5))


def run():
    fitted=train()
    lock=stamp(HERE/'lock.json')
    speed=load(5)
    paths,_,walks=mf.validation()
    rows={k:[] for k in ARMS}
    groups={p:{k:Counter(marks=0,displayDifference=0) for k in ('recent','other')} for p in ARMS}
    alarms={k:[] for k in MODELS}
    for n,(obs,y) in enumerate(walks,1):
        t,scores,out=checked(paths,obs,speed,fitted)
        results=measure(t,out,y,groups)
        for arm,item in results.items():
            rows[arm].append(item)
        for name,(steps,_) in MODELS.items():
            alarms[name].append(sampled(t,y,results['base'][1],scores[name],steps))
        if n%8==0:print('Development',n,flush=True)
    diagnostic={k:aggregate(v) for k,v in alarms.items()}
    summary={k:mf.summarize(v,rows['base']) for k,v in rows.items()}
    previous=read(HERE/'../horizon_policy/report.json')['arms']
    for name,s in summary.items():
        d=s['display']
        del d['meanESS'],d['refreshes']
        if name in ('base','positive'):
            require(s==previous[name],'Earlier display '+name)
        require(d['frames']==11932 and d['trips']==64 and d['marks']==1034,'Coverage')
        for v in ['3','5']:
            gain=sum(group['gain'+v] for group in groups[name].values())
            lost=sum(group['lost'+v] for group in groups[name].values())
            require(gain-lost==d['hit'+v]-summary['base']['display']['hit'+v] and
                    s['paired'][v]==dict(gained=gain,lost=lost),'Paired accounting')
        print(name,*(d[k] for k in ('starts','affected','hit3','hit5','ends','episodes','recovered')))
    require(read(HERE/'lock.json')['source']==inputs() and lock==stamp(HERE/'lock.json'),'Source drift')
    passed=eligible(summary['gated']['display'],summary['base']['display'])
    save(HERE/'report.json',dict(lock=lock,alarms=diagnostic,arms=summary,changes=groups,
         passed=passed,adopted=False,testOpened=False,fieldVerified=False,reusedDevelopment=True))
    print('Main',diagnostic['short'],'eligible',passed)


if __name__=='__main__':
    run()
