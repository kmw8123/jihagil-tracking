"""Candidate generation and aggregate transitions. No marker input to candidates()."""
import numpy as np

LAGS = (1, 2, 4, 8, 12, 20, 32)
K = len(LAGS)
MODES = ('research','phone','external')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def candidates(t, previous, v):
    t, p, v = np.asarray(t,float), np.asarray(previous,float), np.asarray(v,complex)
    n = len(t)
    check(n and t.shape == v.shape == (n,) and p.shape == (n,3),'Expected row per tick')
    check(np.isfinite(t).all() and np.all(np.diff(t)>0),'Non-increasing timeline')
    good = np.isfinite(v) & np.isfinite(p).all(1)
    connected = (good[1:] & good[:-1] & (p[1:,2] == p[:-1,2])
                 & (abs(np.diff(t)-.5) <= 1.e-6))
    ticks = np.arange(n)
    start = np.maximum.accumulate(np.where(np.r_[True,~connected],ticks,0))
    cum = np.cumsum(np.where(np.isfinite(v),v,0j))
    eligible = ticks[:,None]-start[:,None] >= 2*np.asarray(LAGS)
    # Zero is the existing view, 1..7 the full offsets and 8..14 the 50% mixtures.
    values = np.repeat(p[:,None,:],1+2*K,axis=1)
    for j,lag in enumerate(LAGS):
        i = np.flatnonzero(eligible[:,j])
        a = i-2*lag
        delta = cum[i]-cum[a]
        full = p[a,:2]+np.c_[delta.real,delta.imag]
        values[i,j+1,:2] = full
        values[i,j+1+K,:2] = .5*full+.5*p[i,:2]
    return values,eligible


def count(x):
    return int(np.count_nonzero(x))


def summary(rows, eligible):
    n = len(rows)
    check(rows.shape==(n,1+2*K,3) and eligible.shape==(n,K),'Missing hypothesis')
    same = rows[:,0,1].astype(bool)
    check(np.all(rows[:,:,1:]==rows[:,:1,1:]),'Changed floor or mark group')
    d = rows[:,:,0]
    valid = np.tile(eligible,(1,2))
    check(np.all(valid|(d[:,1:]==d[:,:1])),'Unavailable hypothesis changed position')
    out = dict(n=n, floor=count(same), missing=count(~np.isfinite(d[:,0])),
               eligible=[count(x) for x in eligible.T])
    for radius in (3,5):
        hit = same[:,None] & (d<=radius)
        ok = hit[:,0]
        miss = same & ~ok
        fixed = miss[:,None] & hit[:,1:] & valid
        broken = ok[:,None] & ~hit[:,1:] & valid
        def stats(mask):
            whole, mix = mask[:,:K], mask[:,K:]
            full_hit, mix_hit = whole.any(1), mix.any(1)
            return dict(full=[count(x) for x in whole.T],half=[count(x) for x in mix.T],
                        any_full=count(full_hit),any_half=count(mix_hit),
                        only_half=count(mix_hit & ~full_hit),any=count(mask.any(1)),
                        short=count((whole|mix)[:,:5].any(1)),
                        long_only=count(mask.any(1) & ~(whole|mix)[:,:5].any(1)))
        out[str(radius)] = dict(previous=count(ok),xy=count(miss),
                                ceiling=count(hit.any(1)),unreachable=count(same & ~hit.any(1)),
                                gains=stats(fixed), losses=stats(broken))
    return out
