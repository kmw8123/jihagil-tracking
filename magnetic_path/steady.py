"""Follow magnetic corrections within a fraction of the incumbent screen speed."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.online import cap
from . import evaluate as ev,model as m,read,save,check,stamp,MODES


def apply(t,base,choice,steps,threshold):
    position,gain,_=choice
    raw=m.old.coord(base)
    live=np.isfinite(base).all(1)&np.isfinite(steps)
    reset=np.r_[True,~live[:-1]|~live[1:]|(base[:-1,2]!=base[1:,2])|(abs(np.diff(t)-.5)>1.e-6)]
    begin=np.maximum.accumulate(np.where(reset,np.arange(len(t)),0))
    accept=(gain>threshold)&np.r_[False,gain[:-1]>threshold]&(np.arange(len(t))>begin)
    accept&=np.r_[False,abs(position[1:]-position[:-1]-steps[1:])<=3.]
    result=base.copy()
    last=None
    shift=0j
    for i,z in enumerate(raw):
        if reset[i]:
            shift=0j
        if not np.isfinite(z):
            continue
        if not reset[i]:
            demand=.5*(position[i]-z-shift) if accept[i] else -.35*shift
            shift+=cap(demand,min(.35,.4*abs(z-raw[i-1])))
        target=z+shift
        point=target if last is None else point+cap(target-point,1.5*(i-last))
        result[i,:2]=point.real,point.imag
        last=i
    return result,begin


def average(x,begin):
    z=m.old.coord(x)
    i=np.arange(len(z))
    mean=(z+2*z[np.maximum(begin,i-1)]+z[np.maximum(begin,i-2)])*.25
    last=None
    path=x.copy()
    for j,target in enumerate(mean):
        if not np.isfinite(target):
            continue
        point=target if last is None else point+cap(target-point,1.5*(j-last))
        path[j,:2]=point.real,point.imag
        last=j
    return path


def screens(t,old,choice,v,cut):
    rel,begin=apply(t,old,choice,v,cut)
    return dict(relative=rel,smooth_relative=average(rel,begin),smooth_previous=average(old,begin))


def main(mode):
    check(mode in MODES,'Development only')
    kind='phone' if mode=='phone' else 'research'
    old=read('result-'+mode)
    src=ev.version(mode,kind)
    check(src==old['source'],'Different inputs')
    src.update(stamp('steady.py SMOOTH.md result-'+mode+'.json'))
    bank=read('weights-'+kind)
    threshold=bank['threshold']
    def predict(x):
        return ev.trees.predict(bank['model'],x)
    frozen,_,sizes,counts,active=ev.replay(mode,predict,threshold)
    check(sizes==old['survey'] and counts==old['counts'] and active==old['activity'],'Different replay')
    results=[]
    for item,packet in zip(frozen,ev.control.prior.inputs(mode),strict=True):
        s,i,t,origin,views,choice=item
        site,k,a,_,base,_=packet
        check((site,k)==(s,i),'Changed order')
        np.testing.assert_array_equal(t,a['t'])
        np.testing.assert_array_equal(views['previous'],base)
        smooth=screens(t,base,choice,a['v'],threshold)
        for end in (len(t)//2,len(t)//2+1):
            early=screens(t[:end],base[:end],tuple(z[:end] for z in choice),a['v'][:end],threshold)
            for name,path in early.items():
                np.testing.assert_array_equal(path,smooth[name][:end])
        results.append((s,i,t,origin,dict(previous=base,primary=views['primary'],**smooth),choice))
    report=ev.control.grade(mode,results,threshold)
    for key,g in report['groups'].items():
        for name in ('previous','primary','instant'):
            check(g['scores'][name]==old['groups'][key]['scores'][name],'Different screen')
    check(src==stamp(' '.join(src)) and report['motion']['primary']==old['motion']['primary'],
          'Control changed')
    save('steady-'+mode,dict(source=src,mode=mode,threshold=threshold,counts=counts,**report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
