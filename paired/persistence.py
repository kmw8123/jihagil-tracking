"""Post hoc persistence audit. Accesses references for scoring only."""
import numpy as np
from collections import Counter
from .cache import record,slots,load_geo,files,HERE,dump
from tracking.evaluate import evaluate
from tracking.train import xy

def explain(job):
    r,o,d,s,a,b=record(job)
    g=load_geo(job[0])
    y=np.load(files(job)[1])
    p=xy(y,g['origin'])
    e=evaluate(d['t'],b,y,g['origin'])
    off=e[:,0]>5
    same=e[:,1]==1
    change=e[:,2]==1
    was_off=np.r_[False,off[:-1]]
    starts=~was_off&off
    ge=np.linalg.norm(np.diff(p,axis=0),axis=1)
    far=e[:,0]>15
    n=Counter()
    for name,m in [('origins',starts),('continuing',was_off&off),('recovered',was_off&~off),
                 ('before_change',~was_off&change),('before_stable',~was_off&~change),
                 ('change_origin',starts&change),('stable_origin',starts&~change),
                 ('change_persist',was_off&off&change),('correct_level_xy_continuing',was_off&off&same),
                 ('changed',change),('very_far',far),('far_on_same_level',far&same)]:
        n[name]=int(m.sum())
    n['truth_change_with_xy_distance_over_5m']=int((change&(ge>5)).sum())
    return n

if __name__=='__main__':
    stats={}
    for part in ('validation','test'):
        c=Counter()
        for job in slots(part):c.update(explain(job))
        print(part,c)
        stats[part]=dict(c)
    dump(HERE/'horizontal_audit.json',stats)
