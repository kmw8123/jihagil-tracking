"""Display-only controls. Trajectory scores are never a tracking input."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import evaluate as ev
from . import check, stamp, read, save, freeze, switch, evaluate

ARMS=('replace','lowpass','brake')


def version():
    return switch.version()|stamp('switch.json MOTION.md motion.py')


def reverse(x,y):
    return ((abs(x)>.1)&(abs(y)>.1)&((x.conjugate()*y).real<-.5*abs(x)*abs(y)))


def display(initial,base,active,target,arm):
    check(arm in ARMS and len(base)==len(active)==len(target),'Invalid display input')
    out=np.empty(len(base),complex)
    p=initial
    prev=0j
    brakes=0
    for i,(current,on,fix) in enumerate(zip(base,active,target,strict=True)):
        u=(fix if on else current)-p
        if on and arm=='lowpass':
            u*=.55
        if on and arm=='brake' and reverse(prev,u):
            u=0j
            brakes+=1
        if abs(u)>1.5:
            u*=1.5/abs(u)
        p+=u
        prev=u
        out[i]=p
    return out,brakes


def stats(out,brakes,active,target):
    step=np.diff(out)
    check(np.max(abs(step))<=1.50001,'Speed')
    j=np.flatnonzero(abs(step)>.1)
    turns=reverse(step[j[:-1]],step[j[1:]])
    return Counter(ticks=len(out),changes=int(active.sum()),brakes=brakes,
        direct=int(reverse(step[:-1],step[1:]).sum()),
        within_two=int((turns&(np.diff(j)<=3)).sum()),
        length=abs(step).sum(),lag=abs(out[active]-target[active]).sum())


def compare(rows,original,key):
    totals={k:Counter() for k in ARMS}
    tracks={k:[] for k in ARMS}
    for (s,i),(w,d) in rows.items():
        t=w['t']
        if original is None:
            start=w['begin'].item()
            base=np.full(len(t),start)
            active=np.ones(len(t),bool)
            target=d[key+'_joint']
            floor=w['f']
        else:
            times,origin,_,methods=original[key][s,i]
            np.testing.assert_allclose(t,times,atol=1.e-7,rtol=0.)
            np.testing.assert_allclose(origin,w['origin'],atol=1.e-7,rtol=0.)
            old=methods['location']
            base=old[:,0]+1j*old[:,1]
            start=base[0]
            active=switch.detect(s,i,t)
            target=d[switch.MAP[key]+'_joint']
            floor=old[:,2]
        paths={}
        for arm in ARMS:
            z,b=display(start,base,active,target,arm)
            n=len(t)//2
            early,_=display(start,base[:n],active[:n],target[:n],arm)
            np.testing.assert_array_equal(z[:n],early)
            np.testing.assert_allclose(z[~active],base[~active],rtol=0.,atol=1.e-7)
            totals[arm].update(stats(z,b,active,target))
            paths[arm]=z
        if original is None:
            expected=d[key+'_capped']
        else:
            old=switch.handoff(old,d,active,key,'replace')
            expected=old[:,0]+1j*old[:,1]
        np.testing.assert_allclose(paths['replace'],expected,atol=1.e-7,rtol=0.)
        y=ev.truth(s,i)
        for arm,z in paths.items():
            tracks[arm].append(evaluate.error(t,z,floor,y,w['origin']))
    results={}
    for arm,values in tracks.items():
        a=totals[arm]
        a['length']=round(float(a['length']),2)
        a['lag']=round(float(a['lag']/a['changes']),4)
        results[arm]=dict(evaluate.scores(values),**evaluate.paired(tracks['replace'],values),**a)
    return results


def main():
    src=version()
    check(read('switch')['source']==switch.version(),'Previous run')
    rows=freeze.all_paths()
    orig,_=switch.prev.prepare()
    groups={}
    for group,stream,modes in [('missing',orig,tuple(switch.MAP)),('stress',None,('gps','sparse','radio','combined'))]:
        groups[group]={}
        for k in modes:
            scores=compare(rows,stream,k)
            groups[group][k]=scores
            print(group,k,[(a['pass5'],a['pass3'],a['direct'],a['within_two'],a['lag']) for a in scores.values()])
    check(version()==src,'Source changed')
    save('motion',dict(source=src,groups=groups))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
