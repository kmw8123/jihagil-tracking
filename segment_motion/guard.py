"""Common directional stabilizer and independent consistency check on learned offsets."""
from collections import Counter,deque
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import direction
from . import evaluation as ev,network as net,features as ft,fit,stamp,read,save,check


def version():
    names=' '.join('results-'+k+'.json' for k in ev.MODES)
    return ev.version()|stamp('guard.py GUARD.md ../history_rank/direction.py '+names)


def consistent(old,base,jump,eligible,start):
    out=old.copy()
    recent=deque(maxlen=6)
    last=prev=None
    delta=0j
    moved=0
    for i,z in enumerate(ft.point(old)):
        if not np.isfinite(old[i]).all() or i==start[i]:
            recent.clear()
            delta=0j
        if not np.isfinite(old[i]).all():
            continue
        request=0j
        if not eligible[i] or abs(z-complex(*base[i,:2]))>1.e-5:
            recent.clear()
        else:
            recent.append(jump[i])
            if len(recent)==6:
                mean=sum(recent)/6.
                length=sum(map(abs,recent))/6.
                if abs(mean)>=max(.4,.8*length):
                    request=ft.bound(mean,3.)
                    moved+=1
        delta+=ft.bound(request-delta,.18)
        aim=z+delta
        if prev is not None:
            aim=last+ft.bound(aim-last,(i-prev)*1.5)
        last,prev=aim,i
        out[i,:2]=aim.real,aim.imag
    return out,moved


def project(old,base,v,shift,eligible,start):
    steady,n=consistent(old,base,shift,eligible,start)
    return dict(previous=old,consistent=steady,stabilized=direction.render(old,v),
                together=direction.render(steady,v)),n


def forecast(mode,p,strength):
    records=[]
    count=Counter()
    radio=mode!='phone'
    weight=strength['research' if radio else 'phone']
    for s,i,a,view,old,origin in ev.inputs(mode):
        v=a['v']
        f=ft.features(a['s'],view,v,a['z'],a['score'],radio)
        jump=net.offset(p,f)
        shift=jump*weight
        out,n=project(old,view,v,shift,f[3],f[-1])
        j=len(old)//2
        early,_=project(old[:j],view[:j],v[:j],shift[:j],f[3][:j],f[-1][:j])
        for k,x in out.items():
            np.testing.assert_array_equal(x[:j],early[k])
        records.append((s,i,a['t'],origin,out,jump,view))
        count.update(walks=1,ticks=len(view),requests=n)
    return records,count


def grade(mode,records,counts):
    from tracking.train import xy
    tables={}
    ids={}
    groups=[]
    stats={}
    diag=Counter()
    for s,i,t,origin,views,jump,base in records:
        y=ev.ev.truth(s,i)
        key=ev.ev.points(y)
        groups.extend([ids.setdefault((s,min(key,key[::-1])),len(ids))]*(len(y)-1))
        for k,x in views.items():
            tables.setdefault(k,[]).append(ev.ev.evaluate(t,x,y,origin))
            stats.setdefault(k,Counter()).update(ev.ev.motion(views['previous'],x))
        ix=t.searchsorted(y[1:,0],side='right')-1
        if ix.min()<0:
            raise ValueError('Unsynchronized labels')
        hit=tables['previous'][-1]
        use=(hit[:,1]==1)&(hit[:,0]>5.)
        target=xy(y[1:],origin)
        vector=(target[:,0]+1j*target[:,1])-ft.point(views['previous'])[ix]
        shift=jump[ix]
        at_base=ft.point(base)[ix]+shift
        diag.update(missed=int(use.sum()),towards=int((use&((shift*vector.conj()).real>0.)).sum()),
                    zero=int((use&(abs(shift)<1.e-7)).sum()),
                    direct5=int((use&(abs(at_base-(target[:,0]+1j*target[:,1]))<=5.)).sum()))
    arrays={k:np.vstack(v) for k,v in tables.items()}
    scores={k:ev.ev.tables(z) for k,z in arrays.items()}
    paired={a+'_'+b:ev.ev.paired(arrays[a],arrays[b],np.array(groups)) for a,b in (
        ('previous','consistent'),('previous','stabilized'),('previous','together'),('stabilized','together'))}
    ref=read('results-'+mode)
    check(scores['previous']==ref['scores']['previous'] and stats['previous']==ref['motion']['previous']
          and diag['missed']==scores['previous']['wrong_xy_only'],'Different reference')
    print(mode,[(k,d['pass3'],d['pass5'],d['changes_joint'],d['p90_m'],stats[k]['reverse'])
          for k,d in scores.items()],diag,flush=True)
    return dict(counts=counts,diagnosis=diag,scores=scores,paired=paired,motion=stats)


def main():
    src=version()
    p,strength=fit.load()
    result={}
    for k in ev.MODES:
        data,count=forecast(k,p,strength)
        result[k]=grade(k,data,count)
    check(src==version(),'Changed input')
    save('guard',dict(source=src,results=result))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
