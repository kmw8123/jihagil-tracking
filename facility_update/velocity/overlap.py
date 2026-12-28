"""Post-hoc overlap at the original observation times; never feed labels back."""
import numpy as np
from . import run as bench
from .learn import src,HERE,read,sha

def overlap(v):
    hits={k:(a[:,0]<=5)&(a[:,1]==1) for k,a in v.items()}
    p,c,r,s=[hits[k] for k in ('pdr','pdr_residual','residual','selected')]
    first=v['selected'][:,2]>0
    same=v['selected'][:,1]>0
    both=p|c|r|s
    return dict(points=len(p),any=int(sum(both)),neither=int(sum(~both)),same_floor_lost_all=int(sum(same&~both)),
      selected=int(sum(s)),both_map_variants=int(sum(s|r)),transfer_count=int(sum(first)),
      raw_transfer=int(sum(first&p)),residual_transfer=int(sum(first&r)),
      shared_transfer=int(sum(first&p&r)),new_transfer=int(sum(first&r&~p&~c)),
      any_transfer=int(sum(first&both)),inertial_only=int(sum((p|c)&~r&~s)),
      map_only=int(sum((s|r)&~p&~c)))

def run():
    # The frozen runner reads the held-out labels only after it reproduces
    # every forecast hash. Copy the scores at that boundary.
    scores=[]
    original=bench.score
    def record(*args):
        values=original(*args)
        scores.append(values.copy())
        return values
    bench.score=record
    try:bench.run()
    finally:bench.score=original
    names=['selected','residual','pdr','pdr_residual']
    src.check(len(scores)==4*sum(src.EVAL.values()),'Different scope')
    tab={k:np.vstack(scores[i::4]) for i,k in enumerate(names)}
    prior=read(HERE/'scores.json')['scores']['all']
    for k,x in tab.items():
        src.check(prior[k]['hit5']==int(sum((x[:,0]<=5)&(x[:,1]==1))),'Different order')
    doc=dict(post_hoc=True,field_verified=False,source={k:sha(HERE/k) for k in ['scores.json','sealed.json','overlap.py']},
          diagnostic=overlap(tab))
    src.save_json(HERE/'overlap.json',doc)
    print(doc['diagnostic'])
if __name__=='__main__':run()
