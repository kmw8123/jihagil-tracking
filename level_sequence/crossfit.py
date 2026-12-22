"""Route-grouped survey holdout on the 2022 training proxy, separate from development."""
import numpy as np
from collections import Counter
from corridor_bank.crossfit import split_indices
from tracking.source import LOCAL
from signal_sequence import prepare as p,history as h
from wall_field import control as c
from gap_control.ledger import returns
from .consensus import replay,POLICIES


def replay_proxy(s,v,w,keys,bank):
    """A missing screen counts as unavailable. On resumption discard stale state."""
    valid=np.isfinite(s).all(1)
    if valid.all():
        return replay(s,v,w,'full',keys,bank,False)[0]
    outputs={k:np.full_like(s,np.nan,dtype=float) for k in ('baseline',*POLICIES)}
    edges=np.flatnonzero(np.diff(np.r_[False,valid,False]))
    for start,stop in edges.reshape(-1,2):
        ticks=w['t'][start:stop]
        include=(w['time']>ticks[0]-.5)&(w['time']<=ticks[-1])
        data={k:w[k][include] for k in (*h.PACKET,'selected')}
        data.update({k:w[k][start:stop] for k in ('t','valid','mag')})
        views,_=replay(s[start:stop],v[start:stop],data,'full',keys,bank,False)
        for k,a in views.items():
            outputs[k][start:stop]=a
    return outputs


def score(w,views):
    y=w['mark'][1:]
    i=w['t'].searchsorted(y[:,0],side='right')-1
    ok=(i>=0)&(y[:,0]-w['t'][i]<=.501)
    truth=w['z'][1:][ok]
    transition=(y[:,3]!=w['mark'][:-1,3])[ok]
    table={}
    for name,a in views.items():
        x=a[i[ok]]
        level=x[:,2]==y[ok,3]
        d=abs(x[:,0]+1j*x[:,1]-truth)
        table[name]=np.column_stack((level&(d<=3),level&(d<=5),level,d<=5,transition))
    return (None,table),int((~ok).sum())


def survey_check(files,ctrl,receiver,paired):
    year='2022'
    rows=p.train(year,files)
    items=[]
    counters=Counter()
    switches={}
    for fold,ref,held in split_indices([r['mark'] for r in rows]):
        library=[rows[int(i)] for i in ref]
        keys=h.channels(library)
        bank=h.join([h.marker(w,keys) for w in library])
        for i in held:
            with np.load(LOCAL/year/'features'/f'train-{i:03}.npz',allow_pickle=False) as d:
                if np.isfinite(d['p'][0]):
                    continue
            w=rows[i]
            raw=c.inputs((year,'train',int(i)),ctrl['files'])
            np.testing.assert_array_equal(raw['t'],w['t'])
            unavailable=~np.isfinite(raw['on']).all(1)
            counters['missing_display']+=int(unavailable.any())
            counters['missing_ticks']+=int(unavailable.sum())
            views=replay_proxy(raw['on'],raw['v'],receiver(w),keys,bank)
            entry,missing=score(w,views)
            counters['missing_marks']+=missing
            counters['walks']+=1
            for name,a in views.items():
                switches.setdefault(name,Counter()).update(returns(a[:,2]))
            items.append(entry)
    return dict(folds=4,**counters,scores=paired(items),switches=switches)
