"""Apply one observation-driven rule in all environments. Keep the normal display speed cap."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from .distant import (investigate,display,jobs,cache,output,output_path,load,MODES,corrected,
           source,clock,score,returns,HERE,ROOT,verify,checksum,summary,original,prediction)
from .train import save


def choose(heard,paths):
    i=np.arange(1,len(heard)+1)
    c=np.cumsum(np.r_[0,heard.astype(int)])
    weak=2*(c[i]-c[(i-24).clip(0)])<np.minimum(i,24)
    return np.where(weak,paths['both'],paths['pair'])


def final_file(job,mode):
    f=output_path(job,mode)
    return f.with_name(f.stem+'-selection.npz')


def diagnose(d,z,base,s,y):
    i,true=clock(d,y)
    old=base[i,0]+1j*base[i,1]
    valid=s[i,2]==y[1:,3]
    hit=valid&(abs(s[i,0]+1j*s[i,1]-true)<=5.)
    prev=(base[i,2]==y[1:,3])&(abs(old-true)<=5.)
    goal=valid&(abs(z[i]-true)<=5.)
    a=s[:,0]+1j*s[:,1]
    step=abs(np.diff(a))
    slow=abs(d['active'][1:])<.2
    result=Counter(ticks=len(s),cap=int((step>1.50001).sum()),slow=int((slow&(step>1.)).sum()),
              target=int(goal.sum()),late=int((goal&~hit).sum()),screen_fix=int((hit&~goal).sum()),
              same_missed=int((valid&~goal&~hit).sum()),new=int((hit&~prev).sum()),
              lost=int((prev&~hit).sum()),far=int((abs(a[i]-true)>15.).sum()),
              hand=int(hit.sum()),changes=int((valid&(y[1:,3]!=y[:-1,3])).sum()))
    if result['cap']:raise ValueError('Normal speed exceeded')
    return result


def one(job):
    inputs={}
    for m in MODES:
        d=load(cache(job,m))
        old=load(output_path(job,m))
        q=load(output(job,m))
        r=load(prediction(job,m,'dense'))
        paths=investigate(d,old['target'],q,r)[0]
        z=choose(d['radio'],paths)
        p=display(d,q,z,policy='momentum')
        if m=='full':p=corrected(job,d,p)
        save(final_file(job,m),target=z,screen=p)
        inputs[m]=d,z,dict(prior=original(job,m),steady=old['steady'],selected=p)
    with np.load(source(job),allow_pickle=False) as a:y=a['POSI']
    result={}
    for m,(d,z,paths) in inputs.items():
        stats=diagnose(d,z,paths['prior'],paths['selected'],y)
        if job[0] not in ('2018','2019'):del stats['hand']
        result[m]=score(job,d,paths),stats,{k:Counter(returns(p[:,2])) for k,p in paths.items()}
    return result


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/selection.py','passage_match/SELECT.md',
        'passage_match/distant_lock.json','passage_match/distant.json','passage_match/distant.py',
        'motion_display/screen.py','route_lattice/joint.py')}


if __name__=='__main__':
    verify(HERE/'selection_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,jobs()))
    verify(HERE/'selection.json',summary(rows))
