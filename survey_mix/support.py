"""Separate geometric availability from actual selection in session folds."""
from collections import Counter
import numpy as np
from screen_shift.audit import cells,near,edges,categories,aligned
from . import SITES,stamp,read,save,check,survey as s


def version():
    return s.version()|stamp('support.py survey.json fit.json ../screen_shift/audit.py ../sequence_match/samples.py')


def main():
    src=version()
    index=s.ready()
    files=s.rt.p.ready()
    sites={}
    for site in SITES:
        rows=s.rt.p.train(site,files)
        geometry=[cells(w) for w in rows]
        marks=[w['mark'] for w in rows]
        site_counts=Counter()
        for fold,r,q in s.folds(marks):
            atlas=np.asarray(sorted(set().union(*(geometry[j] for j in r))))
            ref=edges([marks[j] for j in r])
            for i in q:
                history=s.load(site,i,index)
                check(int(history['fold'])==fold,'Mismatched session')
                w=rows[i]
                y=w['mark']
                seen=categories(ref,y)
                k,_=aligned(w['t'],y)
                z=w['z'][1:]
                f=y[1:,3]
                support=near(atlas,z,f)
                view=history['research_view'][k]
                hit=(view[:,2]==f)&(abs(view[:,0]+1j*view[:,1]-z)<=5.)
                site_counts.update(marks=len(f),grid5=int(support.sum()),view5=int(hit.sum()),
                                   known=int(seen['target_seen'].sum()),
                                   repeated=int(seen['route_seen'].sum()),
                                   repeated_hit=int((seen['route_seen']&hit).sum()),
                                   adjacent=int((seen['forward']|seen['reverse_only']).sum()),
                                   unsupported_hit=int((~support&hit).sum()))
        sites[site]=site_counts
    total=sum(sites.values(),Counter())
    check(index==s.ready() and files==s.rt.p.ready() and total['known']==read('survey')['total']['known']
          and total['view5']==read('fit')['total']['session']['pass5'] and src==version(),'Coverage mismatch')
    print(total)
    save('support',dict(source=src,sites=sites,total=total))


if __name__=='__main__':
    main()
