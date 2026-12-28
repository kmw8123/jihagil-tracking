"""All look-ahead below is confined to retrospective scoring."""
from collections import Counter,defaultdict
import numpy as np
from unseen_site import source as src
from unseen_site.metrics import stats,score


def outcome(c,rows,key):
    same=rows[:,1]>0
    good=same&(rows[:,0]<=5)
    for name,test in (('floor',same),('joint',good)):
        result=key+'_'+name
        if test[0]:c[result+'_first']+=1
        elif test.any():c[result+'_later']+=1
        else:c[result+'_never']+=1
        if test.any() and not test[int(test.argmax()):].all():c[result+'_lost_again']+=1
        if len(test)<2:c[result+'_short']+=1
        elif (test[:-1]&test[1:]).any():c[result+'_two']+=1
        else:c[result+'_no_two']+=1


def visits(counts,y,t,tr,registered,scores):
    ix=np.flatnonzero(np.diff(y[:,3])!=0)
    marks=t.searchsorted(y[:,0],side='right')-1
    for i,end in zip(ix,[*ix[1:],len(y)-1],strict=False):
        left=marks[i]+1
        first=marks[i+1]
        finish=marks[end]
        mode='baro' if first>=0 and tr[first][0] else 'absent'
        c=counts[mode]
        c['visits']+=1
        c['up' if y[i+1,3]>y[i,3] else 'down']+=1
        c['one_mark']+=int(end-i==1)
        c['end_of_walk']+=int(end==len(y)-1)
        c['adjacent']+=int(abs(y[i+1,3]-y[i,3])==1)
        target=y[i+1,3]
        seen=[x[1] for x in tr[left:finish+1] if x[1] is not None]
        b=scores['guard'][i:end]
        c['ever_registered_signal']+=int(bool(seen))
        c['prior_floor_wrong']+=int(i>0 and scores['guard'][i-1,1]==0)
        c['first_xy5']+=int(b[0,0]<=5)
        c['first_xy5_wrong_floor']+=int(b[0,0]<=5 and b[0,1]==0)
        c['first_wrong_floor_down']+=int(b[0,1]==0 and y[i+1,3]<y[i,3])
        c['first_wrong_floor_up']+=int(b[0,1]==0 and y[i+1,3]>y[i,3])
        if target not in registered:reason='target_unregistered'
        elif target not in seen:reason='no_target_signal'
        else:reason='target_heard'
        c[reason]+=1
        if not b[:,1].any():
            c['never_'+reason]+=1
            c['never_floor_xy5_points']+=int(sum(b[:,0]<=5))
            c['never_floor_points']+=len(b)
            c['never_floor_multi']+=int(len(b)>=2)
        elif not b[0,1]:
            c['recovered_'+reason]+=1
            j=int(np.argmax(b[:,1]))
            c['later_floor_first_next_mark']+=int(j==1)
            c['later_floor_within_10s']+=int(y[i+1+j,0]-y[i+1,0]<=10.)
        for k,s in scores.items():outcome(c,s[i:end],k)


def evaluate(data,extra):
    totals=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(Counter)
    events=Counter()
    for (f,t,items),(site,reg,tr) in zip(data,extra,strict=True):
        y=src.label(f)
        scores={k:score(t,result[0],y) for k,result in items.items()}
        for k,s in scores.items():
            totals['all'][k].append(s)
            totals[site+('_baro' if tr[-1][0] else '_absent')][k].append(s)
        visits(counts,y,t,tr,reg,scores)
        for _,_,vote,flip in tr:
            events['strong']+=int(vote==1)
            events['weak']+=int(vote==-1)
            events['exit']+=int(flip==-1)
            events['return']+=int(flip==1)
        events['different_ticks']+=int(sum(~np.all(np.isclose(items['guard'][0],items['revisit'][0],
                                                 atol=1e-8,rtol=0,equal_nan=True),axis=1)))
    tables={k:{a:stats(v) for a,v in pairs.items()} for k,pairs in totals.items()}
    for c in counts.values():
        for k in ('guard','revisit'):
            for tag in ('floor','joint'):
                src.check(sum(c[k+'_'+tag+'_'+r] for r in ('first','later','never'))==c['visits'],'Denominator')
    src.check(sum(c['visits'] for c in counts.values())==tables['all']['guard']['transition'],'Visits')
    return dict(**tables,visits={k:dict(v) for k,v in counts.items()},events=dict(events),
                independent=False,field=False)
