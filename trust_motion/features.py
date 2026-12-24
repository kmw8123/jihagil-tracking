"""Translation and rotation invariant indicators, available on the current tick."""
import numpy as np
from survey_reverse import cross,fusion
from . import check

WINDOWS=(6,16,40,120)
WIDTH=19*(1+len(WINDOWS))+6*len(WINDOWS)


def xy(a):
    return a[:,0]+1j*a[:,1]


def proposal(base,v,raw,q):
    d={'v':v,'previous':raw,'augmented':raw,'raw_previous':raw,'raw_augmented':raw,
       'q_previous':q,'q_augmented':q}
    return cross.damp(fusion.apply(base,d,'follow'))


def features(base,alt,v,raw,q):
    n=len(base)
    check(base.shape==alt.shape==raw.shape==(n,3) and n and v.shape==(n,) and
          q.shape==(n,6),'Feature inputs')
    check(np.array_equal(base[:,2],alt[:,2],equal_nan=True),'Changed altitude')
    seen=np.isfinite(base).all(1)&np.isfinite(alt).all(1)&np.isfinite(v)
    valid=seen&np.isfinite(raw).all(1)&(base[:,2]==raw[:,2])
    change=~seen | np.r_[True,(base[1:,2]!=base[:-1,2]) | ~seen[:-1]]
    i=np.arange(n)
    start=np.maximum.accumulate(i*change)
    a,b=(np.where(seen,xy(p),0j) for p in (base,alt))
    c=np.where(valid,xy(raw),a)
    delta=np.where(~change,v,0j)
    da,db=(np.where(change,0j,np.diff(z,prepend=0j)) for z in (a,b))
    mass,runner,_,power,peak,_=np.where(valid[:,None],q,0.).T
    ratio=power/np.maximum(.00001,peak)
    solid=(mass>.40)&(runner<.46)&(power>.024)&(ratio>.22)
    frame=np.column_stack([abs(a-b),np.minimum(abs(a-c),40.),np.minimum(abs(b-c),40.),
            abs(delta),abs(da),abs(db),abs(da-delta),abs(db-delta),
            abs(da-db),abs(da)>1.48,abs(db)>1.48,valid,solid,
            mass,runner,mass-runner,power,peak,ratio])
    parts=[frame]
    sums=np.vstack([np.zeros(frame.shape[1]),frame.cumsum(0)])
    u=delta.cumsum()
    for w in WINDOWS:
        lo=np.maximum(i-w+1,start)
        j=np.maximum(lo-1,start)
        left=(sums[i+1]-sums[lo])/(i+1-lo)[:,None]
        drift=u-u[j]
        aa,bb=a-a[j],b-b[j]
        parts.extend([left,np.column_stack([abs(aa),abs(bb),abs(drift),
            abs(aa-drift),abs(bb-drift),abs(aa-bb)])])
    x=np.column_stack(parts)
    check(x.shape==(n,WIDTH) and np.isfinite(x).all(),'Invalid features')
    return x.astype('f4')
