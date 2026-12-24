"""Post-hoc attribution. Evaluation coordinates never feed the policy."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from corridor_posterior import inputs
from route_transfer.evaluate import truth
from tracking.train import xy
from . import landing,combine,frames,replay,save,read,stamp,check

CASES=('research','external')


def classify(t,origin,marks,display,views,d):
    # The proposed grid at a half tick has only been evaluated at the last
    # full tick. Move it forward by that intervening inertial step if valid.
    ix=t.searchsorted(marks[1:,0],side='right')-1
    check((ix>=0).all() and (marks[1:,0]-t[ix]<=.501).all(),'Marker schedule')
    target=xy(marks[1:],origin)
    target=target[:,0]+1j*target[:,1]
    floor=marks[1:,3]
    valid=np.isfinite(display[ix]).all(1)
    same=valid&(display[ix,2]==floor)
    close=lambda a:abs(frames.field.coords(a)[ix]-target)<=5.
    success=same&close(display)
    choice=np.column_stack([close(v) for v in views.values()]).any(axis=1)
    good,start,u,_=frames.field.parts(d)
    j=(ix//2)*2
    usable=good[ix]&(start[ix]<=j)
    _,loc,ok=(np.concatenate(r) for r in zip(*frames.batches(d,j),strict=True))
    moved=loc+(u[ix]-u[j])[:,None]
    eligible=(abs(moved-target[:,None])<=5.)&ok&usable[:,None]
    # Assign each failure only to the first applicable category.
    masks={}
    left=np.ones(len(ix),bool)
    for name,rule in [('hit',success),('missing',~valid),('floor',~same),
                      ('other_screen',choice),('latest_grid',eligible[:,:8].any(1)),
                      ('older_grid',eligible[:,8:].any(1)),('invalid',~usable)]:
        masks[name]=left&rule
        left&=~rule
    masks['outside']=left
    change=np.diff(marks[:,3])!=0
    def subset(selected):
        return Counter(points=int(selected.sum()),**{k:int((a&selected).sum()) for k,a in masks.items()})
    return dict(all=subset(np.ones(len(ix),bool)),change=subset(change),same=subset(~change))


def main():
    src=stamp('audit.py scores.json combined.json landing.json frames.py replay.py combine.py landing.py '
              '../route_transfer/evaluate.py ../tracking/train.py ../corridor_posterior/inputs.py')
    out={}
    for mode in CASES:
        extra=mode=='external'
        totals={k:Counter() for k in ('all','same','change')}
        if extra:
            site=combine.study.site
            manifest=site.ready()
            _,models=combine.infer.train.ready()
            building=None
            data=landing.frozen()
        else:
            query={(s,i):q for s,i,q in inputs.rows(mode,inputs.ready())}
            data=replay.frozen(mode)
        for s,i,record,paths in data:
            if extra:
                if s!=building:
                    atlas=combine.infer.field.build(site.training(s,manifest))
                    building=s
                w=site.load(s,site.codes(s,'validation')[i],manifest)
                b=paths['features']
                radio=combine.grid(w,w['v'],b[:,2],atlas,models)
                d=dict(base=b,v=w['v'],reference=b[:,2],**radio)
                display=paths['protected']
            else:
                d=frames.field.stream(query.pop((s,i)),len(record['t']))
                display=paths['cautious']
            v=classify(record['t'],record['origin'],truth(s,i),display,paths,d)
            for k in totals:
                totals[k].update(v[k])
        check(extra or not query,'Lost queries')
        print(mode,totals,flush=True)
        out[mode]=totals
    save('audit',dict(source=src,groups=out))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
