"""Lock a factorial comparison on training people. Validate without tuning."""
import sys
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from lift_walk import stairs,delay,study as previous
from .vectors import HERE,raw,signals,require,review,run,POSITIONS
from .components import inputs
from .learning import fit

def version():
    before=review.read(raw.HERE/'freeze.json')
    require(previous.version()==before['version'],'Previous source')
    return dict(previous=review.stamp(raw.HERE/'validation.json'),delay=review.stamp(raw.HERE/'delay.py'),
                train=review.stamp(raw.HERE/'freeze.json'),base=before['version']['source'],
                source={f:review.stamp(HERE/f) for f in ('PLAN.md','vectors.py','components.py','learning.py','study.py')})

def compare(before,after):
    return dict(
        both=int((before&after).sum()),previousOnly=int((before&~after).sum()),
        newOnly=int((after&~before).sum()),neither=int((~after&~before).sum()))

def summarize(batches,hours):
    per={}
    mat=[]
    errors=Counter()
    for place,records in batches.items():
        outcomes=[r for batch,_,_,_ in records for r in batch]
        hits=np.array([v=='hit' for v,d in outcomes],bool)
        mat.append(hits)
        lag=[s for _,delays,_,_ in records for s in delays]
        reasons=sum((r for _,_,_,r in records),Counter())
        count=sum(int(c.sum()) for _,_,c,_ in records)
        require(count==sum(reasons.values())-reasons['farWalk'],'Unmatched counts')
        errors.update(reasons)
        per[place]=dict(hit=int(hits.sum()),opposite=sum(v=='opposite' for v,d in outcomes),
            held=sum(v=='held' for v,d in outcomes),up=sum(v=='hit' and d==1 for v,d in outcomes),
            down=sum(v=='hit' and d==-1 for v,d in outcomes),extra=count,farWalk=reasons['farWalk'],
            medianLagSec=round(float(np.median(lag)),3) if lag else None,perHour=round(count/hours,3))
    correct=np.array(mat)
    extra=sum(s['extra'] for s in per.values())
    return dict(perPosition=per,hit=int(correct.sum()),allFour=int(correct.all(0).sum()),
        total=correct.size,extra=extra,other=dict(errors),farWalk=errors['farWalk'],
        extrasPerDeviceHour=round(extra/(hours*4),3)),correct

def score(models,rows,table):
    aggregates={m:{p:[] for p in POSITIONS} for m in models}
    for user,k,v,y,ticks in table:
        for name,model in models.items():
            p=model.predict_proba(v[:,:model.n_features_in_]).round(10)
            alerts=stairs.alerts(p,ticks)
            m=len(ticks)//2
            require(stairs.alerts(p[:m],ticks[:m])==[r for r in alerts if r[0]<ticks[m]],'Future')
            aggregates[name][POSITIONS[k]].append((*stairs.tally(y,alerts),delay.reasons(y,alerts)))
    stats={};mat={}
    hours=sum((len(y)-1)/80 for _,x,y in rows)/3600
    for name,recs in aggregates.items():
        stats[name],mat[name]=summarize(recs,hours)
    old=stats['original_norm']
    base=review.read(raw.HERE/'validation.json')['stairs']['fused']
    require(old['other']==review.read(raw.HERE/'delay.json')['statistics']['fused']['combined'],'Original extras')
    for k,r in old['perPosition'].items():
        a=base['perPosition'][k]
        require(all(r[label]==value for label,value in a['counts'].items()) and
                (r['up'],r['down'],r['extra'],r['medianLagSec'])==
                (a['correctUp'],a['correctDown'],a['unmatched'],a['medianLagSec']),'Control mismatch')
    new=stats['expanded_axes']
    before,after=mat['original_norm'],mat['expanded_axes']
    advances=(new['hit']>=old['hit'] and new['allFour']>=old['allFour'] and
              new['extra']<old['extra'] and new['farWalk']<old['farWalk'])
    return dict(arms=stats,paired=compare(before,after),pairedAll=compare(before.all(0),after.all(0)),
            meetsDevelopmentRule=advances,prefixChecks=len(models)*len(table),windowChecks=len(table)*3)

def main(mode):
    require(mode in ('train','compare'),'Scope')
    stamp=version()
    models,report,train_users=fit()
    require(stamp==version(),'Changed during training')
    run.save(HERE/'freeze.json',dict(version=stamp,**report))
    if mode=='train':return
    data,xyz,h=signals('validation')
    require(not train_users&{w for w,x,y in data} and len(set(w for w,x,y in data))==6,'Leak')
    table,inp=inputs(data,xyz,'validation',h)
    summary=previous.overview(data)
    require(summary==review.read(raw.HERE/'validation.json')['validation'],'Different validation')
    r=score(models,data,table)
    require(stamp==version(),'Changed during evaluation')
    run.save(HERE/'development.json',dict(frozen=review.stamp(HERE/'freeze.json'),source=h,inputs=inp,
        overview=summary,developmentReuse=True,stationTracks=0,fieldVerified=False,sealedUsersRead=0,**r))
    for name,row in r['arms'].items():
        print(name,[row[k] for k in ('hit','allFour','extra','farWalk')])
    print('Follow-up',r['meetsDevelopmentRule'])

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
