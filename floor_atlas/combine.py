"""Test a conditional horizontal and floor handoff, on the original sensor schedules."""
from collections import Counter
import numpy as np
from path_align import cache
from threadpoolctl import threadpool_limits
from future_risk import trees
from . import replay,gate,joint,repeat,confidence,check,evaluate as ev,stamp,read,save


def version():
    return ev.version()|repeat.version()|confidence.version()|stamp('combine.py repeat.json confidence.json results.json')


def paths(w,r,models):
    x,z,level=joint.measure(w,r)
    return {k:joint.expand(w,z,level,trees.predict(model['model'],x)) for k,model in models.items()}


def bounded(base,path):
    # A pending offset can disappear on a floor handoff. Cap the final position
    # against the previous rendered frame, including that reset.
    if np.array_equal(base,path):
        return path
    prev=base[:,0]+1j*base[:,1]
    target=path[:,0]+1j*path[:,1]
    out=target.copy()
    out[0]=prev[0]
    for i in range(1,len(out)):
        d=target[i]-out[i-1]
        cap=max(1.5,abs(prev[i]-prev[i-1]))
        if abs(d)>cap:
            out[i]=out[i-1]+joint.limit(d,cap)
    return np.c_[out.real,out.imag,path[:,2]]


def variants(base,w,h,models):
    yield 'prior',base
    for key,obs in h.items():
        for name,cut,immediate in [('primary',models[key]['cut'],False),('limited',.8,False),('direct',.8,True)]:
            path=joint.apply(base,obs,cut,bool(w['pressure']),immediate)
            yield key+'_'+name,path if immediate else bounded(base,path)


def prepare(models):
    sensors={}
    checks=Counter()
    for s,i,w,r in replay.walks('validation'):
        check('mark' not in w and 'z' not in w,'Reference position')
        h=paths(w,r,models)
        n=len(w['t'])//2
        early=paths({k:w[k][:n] for k in ('v','mag','valid')},
           {k:v if k=='levels' else v[:(n+1)//2] for k,v in r.items()},models)
        for k,data in early.items():
            for short,long in zip(data,h[k],strict=True):
                np.testing.assert_allclose(short,long[:n],rtol=0.,atol=1.e-10)
        sensors[s,i]=w,h,early
    results={}
    for mode in ev.MODES:
        for s,i,record in cache.walks(mode):
            w,h,early=sensors[s,i]
            b=record['base']
            n=len(b)//2
            np.testing.assert_allclose(record['t'],w['t'],atol=1.e-8,rtol=0.)
            out=dict(variants(b,w,h,models))
            for k,a in variants(b[:n],w,early,models):
                np.testing.assert_array_equal(a,out[k][:n])
                if bool(w['pressure']):
                    np.testing.assert_array_equal(out[k][:,2],b[:,2])
            results.setdefault((s,i),{})[mode]=out
            checks.update(walks=1,ticks=len(b),cuts=1)
    check(len(results)==63 and checks['walks']==126 and checks['ticks']==113066,'Missing comparisons')
    return sensors,results,checks


def score(mode,sensors,results):
    summary={}
    activity={}
    accepted={}
    for (s,i),views in results.items():
        w,h,_=sensors[s,i]
        y=ev.ev.truth(s,i)
        t=w['t']
        j,ok=gate.at(t,y)
        check(ok.all(),'Time alignment')
        changed=np.diff(y[:,3])!=0
        masks={'all':np.ones(len(j),bool),'change':changed,
           'present' if bool(w['pressure']) else 'absent':np.ones(len(j),bool),
           'multi' if changed.any() else 'single':np.ones(len(j),bool)}
        if not w['pressure']:
            masks['absent_change']=changed
        for method,value in h.items():
            center,f,q=value
            z=np.c_[center.real,center.imag,f]
            norm=ev.ev.evaluate(t,z,y,w['origin'])
            valid=(norm[:,0]<=5.)&(norm[:,1]==1)
            for cut in joint.CUTS:
                selected=q[j]>=cut
                c=accepted.setdefault(method,{}).setdefault(str(cut),Counter())
                c.update(used=int(selected.sum()),pass5=int((selected&valid).sum()))
        for name,path in views[mode].items():
            err=ev.ev.evaluate(t,path,y,w['origin'])
            floor=err[:,1]==1
            hit=floor&(err[:,0]<=5.)
            if name=='prior':
                prev=hit
                prevf=floor
            dist=np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)
            step=np.linalg.norm(path[:,:2]-views[mode]['prior'][:,:2],axis=1)
            a=activity.setdefault(name,Counter())
            a.update(ticks=len(path),walks=1,over3mps=int((dist>1.50001).sum()),shift=int((step>.01).sum()),
                level_change=int((path[:,2]!=views[mode]['prior'][:,2]).sum()),**gate.events(path[:,2]))
            for k,m in masks.items():
                q=summary.setdefault(k,{}).setdefault(name,Counter())
                q.update(points=int(m.sum()),floor=int((m&floor).sum()),pass5=int((m&hit).sum()),
                   pass3=int((m&floor&(err[:,0]<=3.)).sum()),gained=int((m&hit&~prev).sum()),
                   lost=int((m&~hit&prev).sum()),fixed=int((m&floor&~prevf).sum()),
                   broken=int((m&~floor&prevf).sum()))
    return dict(groups=summary,displays=activity),accepted


def main():
    src=version()
    banks={k:read(k) for k in ('confidence','repeat')}
    check(banks['confidence']['source']==confidence.version() and
         banks['repeat']['source']==repeat.version()|stamp('train.json'),'Mismatched weights')
    w,results,checks=prepare(banks)
    table={}
    accepted=None
    for mode in ev.MODES:
        table[mode],current=score(mode,w,results)
        check(not accepted or accepted==current,'Fix model relied on prior')
        accepted=current
        for k,v in table[mode]['groups']['all'].items():
            a=table[mode]['displays'][k]
            print(mode,k,v['pass5'],v['pass3'],v['floor'],v['gained'],v['lost'],a['back10'],a['over3mps'])
    check(version()==src,'Input changed')
    save('combined',dict(source=src,controls=checks,accepted=accepted,conditions=table))
    print('joint reliability',accepted,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
