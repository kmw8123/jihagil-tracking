"""A causal bank in displacement coordinates. No marker or survey inputs."""
from typing import NamedTuple
import numpy as np

POOLS = {'grid1':slice(0,1), 'grid3':slice(0,3), 'grid8':slice(0,8),
         'screens':slice(8,11), 'magnetic':slice(11,12), 'combined':slice(0,12)}


class Bank(NamedTuple):
    offset: np.ndarray
    u: np.ndarray
    begin: np.ndarray


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def bank(t,v,early,view,base,z,score,target,gain):
    """Each nonempty cell is a new birth. Age by shifting the frame, not each cell."""
    n=len(t)
    check(n and t.shape==v.shape==target.shape==gain.shape==(n,) and
          z.shape==score.shape==((n+1)//2,8) and
          all(x.shape==(n,3) for x in (early,view,base)),'Stream lengths')
    check(np.isfinite(t).all() and np.all(abs(np.diff(t)-.5)<1.e-6)
          and np.isfinite(v).all() and all(np.isfinite(x).all() for x in (early,view,base)),
          'Discontinuous input')
    level=base[:,2]
    check(np.array_equal(view[:,2],level),'Different display floors')
    check(((score>=0)&(score<=1)).all() and np.isfinite(z[score>0]).all()
          and np.all(np.isfinite(gain)|np.isneginf(gain)) and np.isfinite(target[np.isfinite(gain)]).all(),
          'Invalid candidate')
    u=np.cumsum(v,dtype=complex)
    begin=np.maximum.accumulate(np.where(np.r_[True,np.diff(level)!=0],np.arange(n),0))
    offset=np.full((n,12),np.nan+0j,dtype=complex)
    order=np.argsort(-score,axis=1,kind='stable')
    offset[::2,:8]=np.take_along_axis(np.where(score>0,z,np.nan),order,axis=1)
    for j,x in enumerate((early,view,base),8):
        offset[:,j]=x[:,0]+1j*x[:,1]
    # route_transfer.combined.project can revise the estimated floor. Never
    # relabel an earlier grid or pre-handoff screen as being on the new floor.
    offset[early[:,2]!=level,:9]=np.nan
    offset[:,11]=np.where(np.isfinite(gain),target,np.nan)
    offset-=u[:,None]
    return Bank(offset,u,begin)


def window(b,i):
    """All candidates available at tick i. Called without marker coordinates."""
    check(0<=i<len(b.begin),'Unknown tick')
    birth=np.arange(b.begin[i],i+1)
    age=i-birth
    current=(age[:,None]==0)|((np.arange(12)<8)&(age[:,None]==1))
    return b.offset[birth]+b.u[i],age,current


def judge(b,i,point,radius):
    """Only this scoring step uses the marker. Ages are counted in half seconds."""
    check(np.isfinite(point) and radius in (3,5),'Invalid truth or radius')
    z,age,now=window(b,i)
    live=np.isfinite(z)
    hit=live&(abs(z-point)<=radius)
    miss=live&~hit
    result={}
    for name,key in POOLS.items():
        times=age[hit[:,key].any(1)]
        past=age[(hit[:,key]&~now[:,key]).any(1)]
        current=bool((hit[:,key]&now[:,key]).any())
        recent=times[times<=24]
        result[name]=dict(
            current=current, previously=bool(past.size), latest=int(times[-1]) if times.size else -1,
            repeated=bool(recent.size and recent[0]-recent[-1]>=4),
            miss_now=bool((miss[:,key]&now[:,key]).any()),
            miss_12=bool(miss[-25:,key].any()), any_valid=bool(live[:,key].any()),
            current_valid=bool((live[:,key]&now[:,key]).any()))
    return result


def summarize(rows):
    """Rows are tuples of final display error, same-floor flag, and judge output."""
    n=len(rows)
    same=sum(bool(s) for _,s,_ in rows)
    good=[j for ok,s,j in rows if ok and s]
    bad=[j for ok,s,j in rows if not ok and s]
    check(len(good)+len(bad)==same,'Unaccounted cases')
    pools={}
    for name in POOLS:
        misses=[m[name] for m in bad]
        wins=[m[name] for m in good]
        age=np.array([m['latest'] for m in misses],int)
        current=np.array([m['current'] for m in misses],bool)
        past=~current & (age>=0)
        count=lambda x:int(np.count_nonzero(x))
        parts=dict(now=count(current),past_4=count(past&(age<=8)),
                   past_4_12=count(past&(age>8)&(age<=24)),
                   past_12_32=count(past&(age>24)&(age<=64)),
                   past_older=count(past&(age>64)),none=count(age<0))
        check(sum(parts.values())==len(misses),'Incomplete age split')
        pools[name]=dict(**parts,
            now_and_past=sum(m['current'] and m['previously'] for m in misses),
            no_birth=sum(not m['any_valid'] for m in misses),
            no_current=sum(not m['current_valid'] for m in misses),
            possible_12=count((age>=0)&(age<=24)),
            repeat_12=sum(m['repeated'] for m in misses),
            repeat_past_only_12=sum(m['repeated'] and not m['current'] for m in misses),
            win_exposed_now=sum(m['miss_now'] for m in wins),
            win_exposed_12=sum(m['miss_12'] for m in wins))
    return dict(n=n,floor_miss=n-same,success=len(good),horizontal=len(bad),pools=pools)
