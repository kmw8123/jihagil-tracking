"""Follow-up on reversals, keeping the original trajectories intact."""
from collections import Counter
import json

import numpy as np
from altitude_transfer.pressure import require
from yaw_anchor.motion import reverse
from . import model,study

ARMS = ('ema','damped')
OUTPUT = study.HERE/'smooth.json'


def version():
    return study.version()|study.stamp('smooth.py SMOOTH.md aggregate.json ../yaw_anchor/motion.py')


def stabilize(base,fused,arm):
    require(arm in ARMS and base.shape==fused.shape,'Controls')
    out = base.copy()
    last = None
    previous = change = offset = 0j
    for i,row in enumerate(base):
        if not np.isfinite(row).all():
            continue
        cur = complex(*row[:2])
        reset = last is None or i!=last+1 or row[2]!=base[last,2]
        if reset:
            offset = 0j
        else:
            adjust = .2*(complex(*fused[i,:2])-cur-offset)
            offset += model.cap(adjust,.25) if arm=='damped' else adjust
        if last is None:
            previous = cur
        else:
            step = model.cap(cur+offset-previous,1.5*(i-last))
            if not reset and arm=='damped' and reverse(change,step):
                old = cur-complex(*base[last,:2])
                if not reverse(change,old):
                    step = model.cap(old,1.5)
            previous += step
            change = 0j if reset else step
        out[i,:2] = previous.real,previous.imag
        last = i
    return out


def verify(doc):
    old = json.loads(study.OUTPUT.read_text('utf8'))
    study.verify(old)
    require(doc['source']==version(),'Sources changed')
    for prior,new in [(old['activity'],doc['activity']),
                      *[(v,doc['groups'][k]) for k,v in old['groups'].items()],
                      *zip(old['routes'],doc['routes'],strict=True)]:
        require(set(new)==set(prior)|set(ARMS) and all(new[k]==v for k,v in prior.items()),
                'Prior output differs')
    for arm in ARMS:
        a = doc['activity'][arm]
        require(a['ticks']==14739 and a['gaps']==13,'Coverage')
        g = doc['groups']
        for section in [*g.values(),*doc['routes']]:
            b,r = section['protected'],section[arm]
            require(all(b[k]==r[k] for k in ('references','floor_count','missing','level_changes'))
                    and 0<=r['pass3']<=r['pass5']<=r['floor_count'],'Inconsistent labels')
            for k in '35':
                require(b['pass'+k]+r['gain'+k]-r['loss'+k]==r['pass'+k],'Pair mismatch')
        for parts in [doc['routes'],[g['single'],g['multiple']],[g['first'],g['same']],
                      [g['overlap'],g['other']]]:
            for k,n in g['all'][arm].items():
                if not k.endswith('_m'):
                    require(n==sum(p[arm][k] for p in parts),'Partition mismatch')


def main():
    models,known,index = study.train()
    before = version()
    rows,info = study.prepare(models,index)
    for arm in ARMS:
        info[arm] = Counter()
        for _,_,_,views in rows:
            b,q = views['protected'],views['fused']
            a = stabilize(b,q,arm)
            n = len(b)//2
            study.validate_display(b,a)
            np.testing.assert_array_equal(a[:n],stabilize(b[:n],q[:n],arm))
            info[arm].update(study.activity(b,a))
            views[arm] = a
    groups,routes = study.grade(rows,known)
    doc = dict(source=before,groups=groups,routes=routes,activity=info)
    verify(doc)
    study.save(OUTPUT,doc)
    for arm in ARMS:
        print(arm,groups['all'][arm],info[arm],flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
