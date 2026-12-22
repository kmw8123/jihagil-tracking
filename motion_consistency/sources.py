"""Retrospective availability of alternative fixes where every display missed."""
import json
from collections import Counter
import numpy as np
from signal_match.score import seq,known,undirected
from .control import (HERE,OUT,pm,hashfile,get,manifest,verified,load_control,
                     path,result,pos,ARMS,setup,prediction)
from . import fit


def opportunity(w,old,new,i,q,mask):
    """Count independent ticks, not the number of matching candidates in a tick."""
    screen=w['screen']
    v=w['active']
    f=screen[:,2]
    p=np.cumsum(v)
    change=np.cumsum(np.r_[True,f[1:]!=f[:-1]])
    lag=np.arange(25)
    j=(i[:,None]-lag).clip(0)
    valid=(i[:,None]>=lag)&(change[i,None]==change[j])&(f[j]==w['level'][j])
    advance=p[i,None]-p[j]
    reachable=abs(pos(screen)[j]-q[:,None])<=5.+lag*1.5
    def present(z):
        return valid&(abs(z[j]+advance-q[:,None])<=5.)
    raw=w['fix']
    radio=present(raw[:,1]+1j*raw[:,2])&(raw[j,0]==f[j])&(raw[j,3]>0.)
    def field(a):
        near=abs(a['z'][j]+advance[:,:,None]-q[:,None,None])<=5.
        return valid&(a['level'][j]==f[j])&(near&(a['route'][j]>0.)).any(2)
    mag=field(old)
    shape=field(new)
    goal=present(w['target'])
    prior=present(w['prior'])
    visible=present(pos(screen))
    evidence=mag|shape|radio
    c=Counter(n=int(mask.sum()))
    for name,x in [('radio',radio),('original_match',mag),('relative_match',shape),
                   ('evidence',evidence),('target',goal),('prior',prior),('display',visible),
                   ('any',evidence|prior|goal|visible)]:
        for suffix,flags in [('current',x[:,0]),('last_12s',x.any(1)),
             ('early',((lag>=8)&x&reachable).any(1)),
             ('at_least_two',((lag>=8)&x&reachable).sum(1)>=2)]:
            c[name+'_'+suffix]=int((mask&flags).sum())
    return c


def main():
    sig=manifest()
    controls=load_control()
    _,p=setup()
    files=result('matched')['files']
    counts=Counter()
    for job in pm.jobs():
        d=get(job,sig)
        views={k:verified(path(job,k),controls) for k in ARMS}
        old=prediction(job,p)
        new=verified(fit.path(job),files)
        with np.load(pm.source(job),allow_pickle=False) as s:
            y=s['POSI']
        i,q=pm.clock(d,y)
        def hit(r):
            a=r['screen'][i]
            return (a[:,2]==y[1:,3])&(abs(pos(a)-q)<=5.)
        fails=~np.logical_or.reduce([hit(a) for a in views.values()])
        w=views['fast']
        mask=fails&(w['screen'][i,2]==y[1:,3])
        locations,edges,_=known(job[0])
        points=seq(y)
        unfamiliar=np.array([undirected(edge) not in edges for edge in zip(points,points[1:])])
        unknown=np.array([key not in locations for key in points[1:]])
        counts.update(opportunity(w,old,new,i,q,mask))
        counts.update(unseen_location=int((unknown&mask).sum()),unseen_edge=int((mask&unfamiliar).sum()),
                      new_floor=int((mask&(y[1:,3]!=y[:-1,3])).sum()))
    if counts['n']!=result('overlap')['total']['missed_on_all']:
        raise ValueError('Population mismatch')
    log=dict(source=hashfile(HERE/'sources.py'),counts=counts)
    print(counts)
    (OUT/'sources.json').write_text(json.dumps(log,indent=2),'utf8')


if __name__=='__main__':
    main()
