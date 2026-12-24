"""Label-free opportunity masks and separate sparse-marker scoring."""
from collections import Counter
from typing import NamedTuple
import numpy as np

CATEGORIES=('up_to_3','to_5','to_8','to_15','over_15','floor_error','missing')


def check(cond,message):
    if not cond:
        raise ValueError(message)


class Stream(NamedTuple):
    t: np.ndarray
    base: np.ndarray
    begin: np.ndarray
    points: np.ndarray
    eligible: np.ndarray
    confirmed: np.ndarray


def freeze(t,v,d):
    """Check the exact joint candidate mask and a two-tick geometric condition."""
    n=len(t)
    base=d['base']
    check(n and t.shape==v.shape==(n,) and base.shape==(n,3) and
          d['points'].shape==(n,11) and d['begin'].shape==(n,),
          'Input shape')
    check(np.isfinite(t).all() and np.isfinite(v).all() and (abs(np.diff(t)-.5)<1.e-6).all(),
          'Irregular timeline')
    points=d['points'][:,1:].copy()  # the instantaneous seed is outside joint
    valid=np.zeros((n,11),bool)
    valid[d['row'],d['col']]=True
    valid=valid[:,1:].copy()
    live=np.isfinite(base).all(1)
    distance=abs(points-(base[:,0]+1j*base[:,1])[:,None])
    check(np.array_equal(valid,live[:,None]&np.isfinite(points)&(distance>.2)&(distance<=26.)),
          'Different model filtering')
    link=live[:-1]&live[1:]&(base[1:,2]==base[:-1,2])
    begin=np.maximum.accumulate(np.where(np.r_[True,~link],np.arange(n),0))
    check(np.array_equal(begin,d['begin']),'Wrong floor boundary')
    matching=np.zeros_like(valid)
    near=abs(points[1:,:,None]-(points[:-1,None,:]+v[1:,None,None]))<=3.
    matching[1:]=valid[1:]&link[:,None]&(near&valid[:-1,None,:]).any(2)
    return Stream(t,base,begin,points,valid,matching)


def grade(record,times,floors,targets):
    """All reference-based operations occur here, once candidates are frozen."""
    t,base,begin,points,valid,matching=record
    n=len(times)
    check(times.shape==floors.shape==targets.shape==(n,) and n>0 and
          np.isfinite(times).all() and np.isfinite(floors).all() and np.isfinite(targets).all() and
          (np.diff(times)>0).all(),'Invalid references')
    index=t.searchsorted(times,side='right')-1
    k=np.maximum(0,index)
    shown=base[k]
    available=(index>=0)&(times-t[k]<=.501)&np.isfinite(shown).all(1)
    same=available&(shown[:,2]==floors)
    error=(shown[:,0]+1j*shown[:,1])-targets
    dist=abs(error)
    wrong=same&(dist>5.)
    win=same&~wrong
    hit=abs(points[k]-targets[:,None])<=5.
    allowed=valid[k]&hit
    ready=matching[k]&hit
    track,grid=hit[:,:2].any(1),hit[:,2:].any(1)
    fix=wrong&allowed.any(1)
    pair=wrong&ready.any(1)
    count=lambda mask:int(np.count_nonzero(mask))
    row=Counter(walks=1,marks=n,same=count(same),pass3=count(same&(dist<=3.)),pass5=count(win),
                up_to_3=count(same&(dist<=3.)),to_5=count(win&(dist>3.)),
                to_8=count(wrong&(dist<=8.)),to_15=count(wrong&(dist>8.)&(dist<=15.)),
                over_15=count(wrong&(dist>15.)),floor_error=count(available&~same),missing=count(~available),
                same_wrong=count(wrong),wrong_walks=int(wrong.any()),recoverable_walks=int(fix.any()),
                align=count(wrong&track),grid=count(wrong&grid),extra=count(wrong&track&~grid),
                both=count(wrong&grid&track),any_candidate=count(wrong&hit.any(1)),
                eligible=count(fix),eligible_align=count(wrong&allowed[:,:2].any(1)),
                eligible_grid=count(wrong&allowed[:,2:].any(1)),paired=count(pair),
                paired_align=count(wrong&ready[:,:2].any(1)),paired_grid=count(wrong&ready[:,2:].any(1)),
                win_with_false=count(win&(valid[k]&~hit).any(1)),
                win_with_paired_false=count(win&(matching[k]&~hit).any(1)))
    for name,mask in (('near',dist<=8.),('mid',(dist>8.)&(dist<=15.)),('far',dist>15.)):
        row[name+'_eligible']=count(fix&mask)
        row[name+'_paired']=count(pair&mask)
    # Only adjacent measured references. No synthetic reference between them.
    dt=np.diff(times)
    ok=same[1:]&same[:-1]&(floors[1:]==floors[:-1])&(k[:-1]>=begin[k[1:]])
    for limit in (12,30):
        linked=ok&(dt<=limit)
        prev=linked&wrong[:-1]
        repeat=prev&wrong[1:]
        similar=(error[1:]*error[:-1].conjugate()).real>=.5*dist[1:]*dist[:-1]
        for name,val in dict(intervals=dt<=limit,linked=linked,
                after_miss=prev,repeat=repeat,parallel=repeat&similar,
                both_fixable=repeat&fix[1:]&fix[:-1],
                after_win=linked&win[:-1],new_error=linked&win[:-1]&wrong[1:]).items():
            row[name+'_'+str(limit)]=count(val)
    validate(row)
    return row


def validate(r):
    check(sum(r[k] for k in CATEGORIES)==r['marks'] and
          r['same']==r['pass5']+r['same_wrong'] and r['pass5']==r['up_to_3']+r['to_5']
          and r['grid']+r['extra']==r['any_candidate'] and r['paired']<=r['eligible']<=
          r['any_candidate']<=r['same_wrong'] and r['align']==r['extra']+r['both']
          and r['win_with_paired_false']<=r['win_with_false']<=r['pass5'],'Bad partitions')
    for name in ('paired','eligible'):
        check(sum(r[k+'_'+name] for k in ('near','mid','far'))==r[name],'Bad bands')
    for lim in ('_12','_30'):
        check(r['repeat'+lim]<=r['after_miss'+lim]<=r['linked'+lim]<=r['intervals'+lim] and
              r['linked'+lim]==r['after_miss'+lim]+r['after_win'+lim],'Bad pairs')
