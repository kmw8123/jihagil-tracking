"""Post-hoc repeated sensor blocks and training survey coverage, with no saved fingerprints."""
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from signal_match.score import seq,undirected
from signal_match.train import YEARS,N,VAL,source
from corridor_bank.crossfit import split_indices
from .train import HERE,ROOT,verify,checksum

WIDTH=32


def blocks(sensor):
    a=np.ascontiguousarray(sensor[:,-3:],dtype='<f8')
    if len(a)<WIDTH:return np.empty(0,'u8'),a
    # Fast rolling match on all possible starts, then exact equality on all three axes.
    row=a.view('<u8')
    key=row[:,0]^(row[:,1]<<7)^(row[:,2]>>3)
    c=np.cumsum(np.r_[np.uint64(0),key],dtype='u8')
    return c[WIDTH:]-c[:-WIDTH],a


def overlap(sensor,bank):
    key,x=blocks(sensor)
    if not bank:return 0
    val=np.array(list(bank),dtype='u8')
    matches=0
    for n in np.flatnonzero(np.isin(key,val)):
        chunk=x[n:n+WIDTH]
        if any(np.array_equal(ref,chunk) for ref in bank[int(key[n])]):matches+=1
    return matches


def training(bank,sensor):
    key,x=blocks(sensor)
    for i in range(0,len(key),WIDTH):
        if np.ptp(x[i:i+WIDTH],axis=0).max()>1.e-5:
            bank.setdefault(int(key[i]),[]).append(x[i:i+WIDTH].copy())


def coverage(a,b):
    pts=set();edges=set();routes=set()
    for y in a:
        u=seq(y)
        pts.update(u)
        routes.add(undirected(u))
        edges.update(undirected(x) for x in zip(u,u[1:]))
    cnt=Counter()
    for y in b:
        u=seq(y)
        cnt.update(dict(walks=1,marks=len(u)-1,seen=sum(v in pts for v in u[1:]),
             seen_edges=sum(undirected(x) in edges for x in zip(u,u[1:])),
             seen_route=int(undirected(u) in routes)))
    return cnt


def one(yr):
    a=[];b=[];bank={}
    match=Counter()
    for j in range(N[yr]):
        with np.load(source((yr,'train',j)),allow_pickle=False) as f:
            a.append(f['POSI'])
            training(bank,f['ACCE'])
    match['train_blocks']=sum(map(len,bank.values()))
    for j in range(VAL[yr]):
        with np.load(source((yr,'validation',j)),allow_pickle=False) as f:
            b.append(f['POSI'])
            acc=f['ACCE']
            match['validation_windows']+=max(0,len(acc)-WIDTH+1)
            count=overlap(acc,bank)
            match['same_windows']+=count
            match['same_walks']+=int(count>0)
    held=sum((coverage([a[i] for i in left],[a[i] for i in right])
               for s,left,right in split_indices(a)),Counter())
    return dict(sensor=match,held=held,development=coverage(a,b))


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/independence.py','corridor_bank/crossfit.py',
        'signal_match/score.py','signal_match/train.py')}


if __name__=='__main__':
    verify(HERE/'independence_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        results=dict(zip(YEARS,pool.map(one,YEARS),strict=True))
    results['all']={k:dict(sum((r[k] for r in results.values()),Counter())) for k in ('sensor','held','development')}
    print(results['all'])
    verify(HERE/'independence.json',results)
