"""Check how much of the difference survives removing each previously surveyed building."""
import json
from collections import Counter
import numpy as np
from signal_match.score import seq,known,undirected
from . import score,follow,release,evaluate
from .score import ctl,MODES,hashfile,HERE,OUT,read,verified


def signature():
    return dict(base=release.signature(),strata=hashfile(HERE/'strata.py'))


def strata(job,w,views,table,d):
    with np.load(ctl.pm.source(job),allow_pickle=False) as s:
        y=s['POSI']
    keys=seq(y)
    locations,edges,_=known(job[0])
    seen=np.array([x in locations for x in keys[1:]])
    old=np.array([undirected(x) in edges for x in zip(keys,keys[1:])])
    i,q=ctl.pm.clock(d,y)
    hard=evaluate.hard_set(w,i,q,y[1:,3])
    # The known starting point is public to the estimator, never a scored marker.
    from tracking.train import xy
    start=complex(*xy(y[:1],d['origin'])[0])
    still=(abs(start-q)<=5.)&(y[1:,3]==y[0,3])
    rows={}
    groups={'all':np.ones(len(i),bool),'unseen_location':~seen,'unseen_pair':~old,
            'seen_pair':old,'shared_failures':hard,'floor_change':y[1:,3]!=y[:-1,3]}
    for name,mask in groups.items():
        counts=Counter(n=int(mask.sum()),fixed_start=int((still&mask).sum()))
        prev=table['baseline'][:,1].astype(bool)
        for k in views:
            current=table[k][:,1].astype(bool)
            counts[k]=int((mask&current).sum())
            counts[k+'_gain']=int((mask&current&~prev).sum())
            counts[k+'_loss']=int((mask&prev&~current).sum())
        rows[name]=counts
    return rows


def main():
    files=score.predictions()
    controls=ctl.load_control()
    sig=ctl.manifest()
    before=ctl.read('views')
    src=signature()
    info=dict(source=src,modes={})
    by_mode={m:{} for m in MODES}
    sites={m:{} for m in MODES}
    record=read('release')
    for j,job in enumerate(ctl.pm.jobs()):
        w={m:verified(ctl.path(job,m),controls) for m in MODES}
        d=ctl.get(job,sig)
        estimates={}
        for m in MODES:
            p=verified(score.file(job,m,False),files)
            views={'baseline':w[m]['screen']}
            for k in ('pool','single'):
                views[k]=follow.render(w[m],p,k)[0]
                views[k+'_expire']=release.operate(w[m],p,k,'expire')[0]
            estimates[m]=views
        for m,views in estimates.items():
            table=ctl.score_walk(job,d,views)[1]
            result=strata(job,w,views,table,d)
            for name,c in result.items():
                by_mode[m].setdefault(name,Counter()).update(c)
            sites[m].setdefault(job[0],Counter()).update(result['all'])
        if j%20==19:
            print('verified',j+1,flush=True)
    for m in MODES:
        allrows=by_mode[m]['all']
        for k in views:
            if allrows[k]!=record['modes'][m]['scores'][k]['pass5']:
                raise ValueError('Stratified score mismatch')
        outside={yr:{k:allrows[k]-c[k] for k in ('n',*views)} for yr,c in sites[m].items()}
        info['modes'][m]=dict(subsets=by_mode[m],sites=sites[m],remove_one_building=outside)
        print(m,[(yr,c['n'],c['baseline'],c['pool'],c['single']) for yr,c in sites[m].items()],
              by_mode[m]['unseen_location']['single'],flush=True)
    if src!=signature():
        raise ValueError('Strata source changed')
    (OUT/'strata.json').write_text(json.dumps(info,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    main()
