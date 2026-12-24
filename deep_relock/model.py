"""Bidirectional nonparametric survey model. Match query prefixes with online dynamic programming."""
import numpy as np
from signal_sequence import history
from sequence_match.samples import anchors
from survey_reverse.train import reverse
from route_evidence.motion import follow
from . import check

ARMS=('previous','weak','sustained','aligned')


def describe(w,keys):
    n=len(w['t'])
    i=np.arange(0,n,2)
    check(len(i)>0 and np.isfinite(w['v']).all() and
          np.allclose(np.diff(w['t']),.5,atol=1.e-6,rtol=0.),'Invalid input')
    s=np.r_[0j,np.cumsum(w['v'])]
    mag=np.where(w['valid'][:,None],w['mag'],0.)
    radio=history.streams(w,'full',keys)[0]
    prev=np.maximum(0,i-6)
    return dict(wifi=history.unit(radio[i]**1.65).astype('f4'),
                mag=mag[i].astype('f4'),valid=w['valid'][i].astype(bool),
                delta=(mag[i]-mag[prev]).astype('f4'),both=w['valid'][i]&w['valid'][prev]&(i>=6),
                close=s[i+1]-s[(i-1).clip(0)],far=s[i+1]-s[(i-7).clip(0)])


def train(rows):
    keys=history.channels(rows)
    records=[]
    for w in rows:
        r=anchors(w)
        for aligned,idx in ((w,slice(None,None,2)),(reverse(w),slice(None,None,-2))):
            bank=describe(aligned,keys)
            f=aligned['f'][::2]
            bank.update(z=r['z'][idx],level=f,good=r['ok'][idx]&(r['error'][idx]<2.5)
                        &(f==r['floor'][idx]),edge=np.arange(len(f)))
            records.append(bank)
    return keys,{k:np.concatenate([a[k] for a in records]) for k in records[0]}


def unit(d,a):
    return d/np.maximum(a,abs(d))


def differences(q,r,j,similarity):
    a,b=q['far'][j],r['far']
    movement=.66*abs(unit(b,2.)-unit(a,2.))+.28*np.minimum(2.,abs(b-a)/2.5)
    movement+=.28*np.minimum(2.,abs(r['close']-q['close'][j]))
    radio=np.zeros_like(movement)
    if q['wifi'][j].any():
        radio=1.5*(1.-similarity)
    delta=np.linalg.norm(r['delta']-q['delta'][j],axis=1)
    field=np.linalg.norm(r['mag']-q['mag'][j],axis=1)
    magnetic=.44*np.where(r['both']&q['both'][j],np.minimum(1.7,delta/8.),1.)
    magnetic+=.20*np.where(r['valid']&q['valid'][j],np.minimum(1.7,field/12.),1.)
    return movement+radio+magnetic


def decode(w,b,model):
    check(not {'mark','z','f','POSI'}&set(w) and len(b)==len(w['t']),'Query input')
    keys,r=model
    q=describe(w,keys)
    z=r['z']
    score=None
    n=len(q['far'])
    choose=np.full(n,np.nan+1j*np.nan)
    trust=np.zeros(n)
    allowed=[r['edge']>=k for k in (1,2)]
    for j in range(n):
        if j%48==0:
            # Only row j is used at step j. No cross-time normalization.
            sim=q['wifi'][j:j+48] @ r['wifi'].T
        p=b[j*2]
        if not np.isfinite(p).all():
            score=None
            continue
        level=p[2]
        origin=complex(*p[:2])
        if score is not None and not (b[2*j-2:2*j,2]==level).all():
            score=None
        d=np.where(r['good'],abs(z-origin),0.)
        cost=differences(q,r,j,sim[j%48])
        if score is None:
            score=np.minimum(10.,.7*d)
        else:
            one=np.where(allowed[0],np.roll(score,1),1.e5)
            two=np.where(allowed[1],np.roll(score,2)+.52,1.e5)
            score=np.minimum(np.minimum(one,two),np.minimum(score+.60,6.+np.minimum(4.,.25*d)))
        score=.988*score+cost+.011*np.minimum(20.,d)
        score=np.where(r['level']==level,score,1.e5)
        mask=r['good']&(r['level']==level)
        if not mask.any():
            score=None
            continue
        score-=score.min()
        take=np.where(mask,score,1.e5)
        ix=int(take.argmin())
        if take[ix]>3.:
            continue
        near=abs(z-z[ix])<5.
        weights=np.where(near,np.exp(-(take-take[ix])*1.8),0.)
        choose[j]=np.sum(weights*z)/weights.sum()
        margin=take[~near].min(initial=1.e5)-take[ix]
        trust[j]=np.clip(margin/2.5,0.,1.)
    return choose,trust


def apply(w,b,c,trust):
    q=b.copy()
    al=b.copy()
    projected=None
    v=w['v']
    level=None
    run=0
    weight=0.
    for i,a in enumerate(b):
        if not np.isfinite(a).all() or level!=a[2]:
            projected=None
            run=0
            level=a[2]
        if projected is not None:
            projected+=v[i]
        if i%2==0:
            z=c[i//2]
            if not np.isfinite(z):
                projected=None
                run=0
            else:
                run=min(run+1,8) if projected is not None and abs(projected-z)<2.7 else 1
                weight=np.clip((run-2)/4.,0.,1.)*(.25+.75*trust[i//2])
                projected=z
        if projected is not None:
            al[i,:2]=projected.real,projected.imag
            q[i,:2]+=weight*(al[i,:2]-a[:2])
    weak=b+.45*(q-b)
    return dict(previous=b,weak=follow(b,weak,'heading'),sustained=follow(b,q,'heading'),
                aligned=follow(b,al,'heading'))


def predict(w,b,model):
    return apply(w,b,*decode(w,b,model))
