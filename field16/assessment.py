"""Score on measured markers, retaining missed observations and wrong floors."""
from collections import Counter,defaultdict
import numpy as np
from tracking.train import xy
from uah_trial import compare
from outage import evaluate, replay
from .prepare import sv, HERE


def labels(group):
    result = {}
    for i,(route,phone,row,y) in zip(replay.ids(group),evaluate.records(group),strict=True):
        result[i] = route,phone,row['t'],row['origin'],y
    return result


def table(rows,base='prior'):
    data = defaultdict(list)
    profiles = defaultdict(Counter)
    tags = []
    for (route,phone,t,origin,y),views,age in rows:
        k = t.searchsorted(y[1:,0],side='right')-1
        elapsed = np.where(k<0,np.inf,age[k]+y[1:,0]-t[k])
        tags.append(np.c_[elapsed,np.diff(y[:,3])!=0,np.full(len(k),route),np.full(len(k),phone)])
        for name,view in views.items():
            np.testing.assert_array_equal(view[:,2],views[base][:,2])
            np.testing.assert_array_equal(np.isfinite(view),np.isfinite(views[base]))
            data[name].append(compare.evaluate(t,view,y,origin))
            profiles[name].update(compare.profile(view))
    age,h,r,p = np.vstack(tags).T
    sets = dict(all=age>=0,recent=age<=5.,mid=(age>5.)&(age<=15.),stale=age>15.,changed=h==1)
    for k,d in [('phone',p),('route',r)]:
        sets.update({k+'_'+str(int(v)):d==v for v in np.unique(d)})
    errors = {k:np.vstack(v) for k,v in data.items()}
    paired = {k:{s:evaluate.delta(errors[base][m],e[m]) for s,m in sets.items() if m.any()}
              for k,e in errors.items() if k!=base}
    return dict(scores={k:compare.tables(v) for k,v in errors.items()},screens=dict(profiles),paired=paired)


def retrieval(row,field,d,kind):
    _,_,t,origin,y = row
    x = xy(y[1:],origin)
    z = x[:,0]+1j*x[:,1]
    k = t.searchsorted(y[1:,0],side='right')-1
    age = np.where(k<0,np.inf,field['full_age'][k]+y[1:,0]-t[k])
    p = d[kind+'_p'][k]
    dist = abs(d[kind+'_z'][k]-z[:,None])
    ok = (p>0.) & (field['full'][k,2,None]==y[1:,3,None]) & (k[:,None]>=0)
    return np.c_[age,(p[:,0]>0)&(k>=0),ok[:,0]&(dist[:,0]<=5.),(ok&(dist<=5.)).any(1)]


def retrieval_table(rows):
    age,available,first,near = np.vstack(rows).T
    masks = dict(all=age>=0,stale=age>15.,recent=age<=5.)
    return {s:dict(n=int(m.sum()),active=int(available[m].sum()),top=int(first[m].sum()),
              any32=int(near[m].sum())) for s,m in masks.items()}


def checked(group,mode,rows):
    tabled = table(rows)
    old = sv.train.jsonfile(HERE/'../outage/transition.json')[group][mode]
    if tabled['scores']['prior']!=old['scores'] or tabled['screens']['prior']!=old['screens']:
        raise ValueError('Original comparison failed')
    for name,stats in tabled['scores'].items():
        print(group,mode,name,*(stats[m] for m in ('pass3','pass5','median_m','p90_m')),
              tabled['screens'][name]['reverse_1'],flush=True)
    return tabled
