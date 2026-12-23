"""Require recent, direction-consistent evidence and limit the correction velocity."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import estimator as est
from . import check,save,read,stamp,MODES,evaluate as ev0,fit,online,trace

NAMES=('arc','confirm','limit','steady')
ev=ev0.ev


def confirm(a,old,point,gain,length):
    v=a['v']
    good,start=est.segments(a['s'],old,v)
    u=np.cumsum(np.where(good,v,0j))
    i=np.arange(len(v))
    ok=good & (gain>=.1) & (i-length+1>start)
    # Match estimator.adjust's scalar arithmetic exactly at the inclusive 3 m boundary.
    # Subtracting two accumulated positions can change a tie by a few ulps.
    adjacent=np.fromiter((abs(point[k-1]+v[k]-point[k])<=3. for k in range(1,len(v))),bool)
    ok &= np.r_[False,(gain[:-1]>=.1)&adjacent]
    for back in range(2,length):
        j=(i-back).clip(0)
        ok &= (gain[j]>=.1)&(abs(point[j]+(u-u[j])-point)<=3.)
    return ok


def limited(a,old,target,active):
    v=a['v']
    good,start=est.segments(a['s'],old,v)
    path=old.copy()
    raw=est.coord(old)
    latest=None
    residual=0j
    for i,base in enumerate(raw):
        if not good[i] or start[i]==i:
            residual=0j
        elif latest==i-1:
            desired=est.cap(target[i]-base,32.) if active[i] else .85*residual
            amount=min(.25,max(.05,.35*abs(base-raw[i-1])))
            residual+=est.cap(desired-residual,amount)
        if not np.isfinite(base):
            continue
        q=base+residual
        last=q if latest is None else last+est.cap(q-last,1.5*(i-latest))
        path[i,:2]=last.real,last.imag
        latest=i
    return path


def display(a,old,point,gain):
    two=confirm(a,old,point,gain,2)
    four=confirm(a,old,point,gain,4)
    basic,n=est.adjust(a['s'],old,a['v'],point,np.where(two,1.,0.),.1,False)
    extra,m=est.adjust(a['s'],old,a['v'],point,np.where(four,1.,0.),.1,False)
    check(n==two.sum() and m==four.sum(),'Incorrect actions')
    return dict(arc=basic,confirm=extra,limit=limited(a,old,point,two),steady=limited(a,old,point,four)),(n,m)


def replay(mode,models):
    outside=mode=='external'
    ready=ev0.site17.ready if outside else fit.sv.rt.p.ready
    src=ready()
    atlas={}
    counts=Counter()
    records=[]
    for site,i,a,view,old,origin in ev0.prior.inputs(mode):
        if site not in atlas:
            rows=ev0.site17.training(site,src) if outside else fit.sv.rt.p.train(site,src)
            atlas[site]=trace.Atlas([trace.encode(w) for w in rows])
            print(mode,site,flush=True)
        data=online.ft.gather(atlas[site],a,view,old,mode!='phone',np.arange(len(old)))
        row,col=np.nonzero(data['valid'])
        score=np.full(data['points'].shape,-np.inf)
        score[row,col]=fit.trees.predict(models['arc'],online.ft.features(data,row,col))
        idx=np.arange(len(old)),score.argmax(1)
        point,gain=data['points'][idx],score[idx]
        paths,(n,m)=display(a,old,point,gain)
        for cut in (len(old)//2,len(old)//2+1):
            prefix={k:a[k][:cut] for k in ('s','v')}
            test,_=display(prefix,old[:cut],point[:cut],gain[:cut])
            for name,x in test.items():
                np.testing.assert_array_equal(x,paths[name][:cut])
            counts.update(cuts=1)
        records.append((site,i,a['t'],origin,dict(previous=old,**paths)))
        counts.update(walks=1,ticks=len(old),two=n,four=m)
    check(ready()==src,'Different survey')
    return records,counts


def grade(mode,records,ref):
    tables=defaultdict(list)
    motion=defaultdict(Counter)
    ids=[]
    routes={}
    multi=[]
    for s,i,t,origin,paths in records:
        y=ev.truth(s,i)
        way=ev.points(y)
        ids.extend([routes.setdefault((s,min(way,way[::-1])),len(routes))]*(len(y)-1))
        multi.extend([np.any(np.diff(y[:,3])!=0)]*(len(y)-1))
        for name,path in paths.items():
            tables[name].append(ev.evaluate(t,path,y,origin))
            motion[name].update(ev.motion(paths['previous'],path))
    joint={k:np.vstack(rows) for k,rows in tables.items()}
    report={}
    for group,mask in [('all',np.ones(len(ids),bool)),('multi',np.asarray(multi)),
                       ('single',~np.asarray(multi)),('changed',joint['previous'][:,2]==1)]:
        if not mask.any():
            continue
        groups=np.unique(np.asarray(ids)[mask],return_inverse=True)[1]
        scores={k:ev.tables(q[mask]) for k,q in joint.items()}
        paired={k:ev.paired(joint['previous'][mask],joint[k][mask],groups) for k in NAMES}
        for key in ('previous','arc'):
            check(scores[key]==ref['groups'][group]['scores'][key] and motion[key]==ref['motion'][key],
                  'Earlier display changed')
        report[group]=dict(scores=scores,delta=paired)
    print(mode,[(k,v['pass3'],v['pass5'],report['multi']['scores'][k]['pass5'],
           motion[k]['reverse'],motion[k]['reverse_2s']) for k,v in report['all']['scores'].items()],flush=True)
    return dict(groups=report,motion=motion)


def main(mode):
    check(mode in MODES,'Unknown mode')
    key='phone' if mode=='phone' else 'research'
    src=ev0.version(mode,key)|stamp('steady.py STABILITY.md result-'+mode+'.json')
    ref=read('result-'+mode)
    records,counts=replay(mode,fit.load(key))
    check(counts['two']==ref['requests']['arc']['active'],
          'Different trigger '+str((counts['two'],ref['requests']['arc']['active'])))
    out=grade(mode,records,ref)
    check(src==stamp(' '.join(src)),'Source changed')
    save('steady-'+mode,dict(source=src,counts=counts,mode=mode,primary='steady',**out))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
