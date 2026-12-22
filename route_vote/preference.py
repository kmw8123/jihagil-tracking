"""At actual fixes, count learned preference for IMU map vs survey hypotheses."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .validate import held,record,clock,jobs,source,load,NAMES,HERE,verify,total


def profile(job):
    d,_,_=record(job)
    q=load(held(job))
    z=q['candidates']
    score=q['rank']
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,t=clock(d,y)
    path=z[:,0]
    hit=abs(z[i]-t[:,None])<=5.
    allowed=d['prior'][i,2]==y[1:,3]
    best=np.argmax(score,axis=1)
    use=z[np.arange(len(z)),best]
    def count(a):return int((a&allowed).sum())
    return dict(ticks=len(z),best=dict(zip(NAMES,np.bincount(best,minlength=len(NAMES)).tolist())),
             within_one_on_path=int((abs(use-path)<=1.).sum()),
             reference_within_one=count(abs(use[i]-path[i])<=1.),
             rank_hit=count(abs(use[i]-t)<=5.),rank_near_prior=count(abs(use[i]-z[i,4])<=1.),
             path_hit=count(hit[:,0]),old_hit=count(hit[:,4]),
             losses_on_original=count(hit[:,4]&(abs(use[i]-t)>5.)),
             losses_returning_to_path=count(hit[:,4]&(abs(use[i]-t)>5.)&(abs(use[i]-path[i])<=1.)),
             gain_over_original=count(~hit[:,4]&(abs(use[i]-t)<=5.)))


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(profile,jobs()))
    s=total(rows)
    print(s)
    verify(HERE/'preference.json',s)
