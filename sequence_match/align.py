"""Local monotone alignment, permitting pauses, speed differences and a new alignment at each step."""
import numpy as np
from signal_sequence import history as h
from . import samples

KEEP=12


def build(rows,ref):
    if not len(ref):
        raise ValueError('Empty reference')
    keys=h.channels([rows[i] for i in ref])
    full=h.join([samples.survey(rows[i],keys,i) for i in ref])
    banks={}
    for floor in np.unique(full['level']):
        a=h.pick(full,full['level']==floor)
        n=len(a['walk'])
        split=np.r_[0,np.flatnonzero(np.diff(a['walk']))+1]
        groups=np.cumsum(np.isin(np.arange(n),split))-1
        link=np.r_[False,(np.diff(a['tick'])==2)&(np.diff(a['walk'])==0)&~a['reset'][1:]]
        prev=np.where(link,0.,1000.).astype('f4')
        for k in ('mag','ok','wifi','ble','err'):
            a[k]=np.ascontiguousarray(np.concatenate((a[k],a[k][::-1])))
        a['speed']=np.r_[a['speed'],a['back_speed'][::-1]]
        a['heading']=np.ascontiguousarray(np.vstack((a['heading'],a['back'][::-1])))
        cost=np.r_[prev,prev[0],prev[:0:-1]]
        a.update(step1=cost,step2=cost+np.roll(cost,1)+.23,step3=cost+np.roll(cost,1)+np.roll(cost,2)+.65,
                 split=split,groups=groups,idx=np.arange(n))
        banks[floor]=a
    return keys,banks


def radio(q,a,key):
    x=q[key]
    y=a[key]
    out=np.zeros((len(x),len(y)),dtype='f4')
    on=x.any(1)
    if on.any():
        out[on]=np.round(x[on].astype(float)@y.astype(float).T,6).astype('f4')
    return out


def fields(q,a):
    wifi=radio(q,a,'wifi')
    ble=radio(q,a,'ble')
    w=q['wifi'].any(1)
    b=q['ble'].any(1)
    # Each fresh scan carries one similarity vote. An absent query is neutral. No survey match on a received channel is negative.
    rf=(wifi-.44*w[:,None].astype('f4'))*4.6+(ble-.30*b[:,None].astype('f4'))*2.25
    heading=np.round(q['heading'].astype(float)@a['heading'].astype(float).T,6).astype('f4')
    v=q['mag'].astype(float)
    m=a['mag'].astype(float)
    dist=np.maximum(0.,np.sum(v*v,1)[:,None]+np.sum(m*m,1)-2*(v@m.T)).astype('f4')
    geo=(1./(1.+dist/72.)-.34)*(q['ok'][:,None]&a['ok'])
    speed=abs(q['speed'][:,None]-a['speed'])
    out=rf+.65*heading+1.6*geo-.48*speed-.10
    return np.round(out,4),wifi,ble,heading,geo


def step(state,r,a,speed):
    best=state-(.18+speed*.65)
    np.maximum(best[1:],state[:-1]-a['step1'][1:],out=best[1:])
    np.maximum(best[2:],state[:-2]-a['step2'][2:],out=best[2:])
    np.maximum(best[3:],state[:-3]-a['step3'][3:],out=best[3:])
    return np.maximum(0.,.94*np.maximum(best,0.)+r)


def choose(state,a):
    n=len(a['walk'])
    score=np.maximum(state[:n],state[:n-1:-1])
    peak=np.maximum.reduceat(score,a['split'])
    # First occurrence within a survey, including under a tie.
    i=np.minimum.reduceat(np.where(score==peak[a['groups']],a['idx'],n),a['split'])
    order=np.argsort(-peak,kind='stable')[:KEEP]
    order=order[peak[order]>0]
    idx=i[order]
    j=np.where(state[idx]>=state[2*n-1-idx],idx,2*n-1-idx)
    return idx,j


def search(q,banks):
    size=(len(q['tick']),KEEP)
    out={k:np.zeros(size,'f4') for k in ('score','error','wifi','ble','direction','mag','instant','reverse')}
    out['z']=np.zeros(size,complex)
    for level,a in banks.items():
        ix=np.flatnonzero(q['level']==level)
        prev=-100
        state=np.zeros(len(a['step1']),'f4')
        for off in range(0,len(ix),32):
            spans=ix[off:off+32]
            evidence=fields(h.pick(q,spans),a)
            for k,t in enumerate(spans):
                if t!=prev+1 or q['reset'][t]:
                    state.fill(0)
                prev=t
                state=step(state,evidence[0][k],a,q['speed'][t])
                i,j=choose(state,a)
                s=slice(0,len(i))
                out['z'][t,s]=a['z'][i]
                out['score'][t,s]=state[j]
                out['error'][t,s]=a['err'][j]
                out['reverse'][t,s]=i!=j
                for key,mat in zip(('instant','wifi','ble','direction','mag'),evidence,strict=True):
                    out[key][t,s]=mat[k,j]
    out['fresh']=q['wifi'].any(1)|q['ble'].any(1)
    out['ticks']=q['tick']
    return out
