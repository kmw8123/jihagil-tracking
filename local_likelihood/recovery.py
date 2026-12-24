"""Post-hoc isolation of floor-only changes and long-distance capture."""
from collections import defaultdict,Counter,deque
from hashlib import sha256
import json
import numpy as np
from altitude_transfer.pressure import require
from local_radio17 import model,study as prior
from temporal_vote import landing
from yaw_anchor.motion import reverse
from . import replay,filter,study

ARMS = ('base_floor','local_floor','single_floor','blend','brake','wide','persistent')
OUTPUT = replay.HERE/'recovery.json'


def source():
    return study.source()|replay.stamp('recovery.py RECOVERY.md aggregate.json')


def extended(b,geo,prob,score,strict):
    pos,level,_,d,_ = geo
    small,chosen = filter.goals(b,prob,score,geo,True)
    offsets = deque(maxlen=4 if strict else 1)
    for t,row in enumerate(b):
        if not np.isfinite(row).all():
            offsets.clear()
            continue
        if t and chosen[t]!=chosen[t-1]:
            offsets.clear()
        mask = prob[t]*(level==chosen[t])
        peak = mask.argmax()
        cluster = mask*(d[peak]<=8.)
        mass = cluster.sum()
        if mass<.60 or score[t,peak]<.2:
            offsets.clear()
            continue
        offsets.append((pos@cluster)/mass-complex(*row[:2]))
        if len(offsets)==offsets.maxlen:
            mean = sum(offsets)/len(offsets)
            if abs(mean)>8. and max(abs(o-mean) for o in offsets)<=3.:
                small[t] = model.cap(mean,25.)
    return filter.screen(b,(small,chosen))


def brake(base,blend):
    result = blend.copy()
    last = None
    change = previous = 0j
    for t,q in enumerate(blend):
        if not np.isfinite(q).all():
            continue
        here = complex(*q[:2])
        if last is None:
            previous = here
        else:
            step = model.cap(here-previous,1.5*(t-last))
            if t==last+1 and reverse(change,step):
                old = complex(*(base[t,:2]-base[last,:2]))
                if not reverse(change,old):
                    step = model.cap(old,1.5)
            previous += step
            change = step if last+1==t else 0j
        result[t,:2] = previous.real,previous.imag
        last = t
    return result


def add(paths,values,geometry):
    level = paths['joint'][:,2]
    base = paths['protected']
    def attach(q):
        return np.c_[q[:,:2],level]
    blend = attach(.5*(paths['fused']+paths['single']))
    score,_,p = values
    return dict(base_floor=attach(base),local_floor=attach(paths['fused']),single_floor=attach(paths['single']),
                blend=blend,brake=brake(base,blend),wide=extended(base,geometry,p,score,False),
                persistent=extended(base,geometry,p,score,True))


def prepare():
    manifest,nets,old,_ = replay.train()
    rows = []
    counts = defaultdict(Counter)
    h = sha256()
    for s,i,d,original in landing.frozen():
        w = replay.site.load(s,replay.site.codes(s,'validation')[i],manifest)
        b = original['protected']
        np.testing.assert_array_equal(w['t'],d['t'])
        np.testing.assert_array_equal(w['origin'],d['origin'])
        def run(x):
            p,v = replay.run(w,x,nets[s],old[s])
            return p,add(p,v,nets[s]['geometry'])
        n = len(b)//2
        paths,new = run(b)
        _,early = run(b[:n])
        for k,q in new.items():
            np.testing.assert_allclose(q[:n],early[k],atol=1.e-7,rtol=0.,equal_nan=True)
            np.testing.assert_array_equal(q[0],b[0])
            prior.validate_display(new['base_floor'],q)
            counts[k].update(prior.activity(new['base_floor'],q))
            counts[k].update(over10=int((np.linalg.norm(q[:,:2]-b[:,:2],axis=1)>10.).sum()))
            h.update(np.rint(np.nan_to_num(q,nan=-1.e6)*1.e6).astype('<i8').tobytes())
        for q in (paths|new).values():
            q.setflags(write=False)
        rows.append((s,i,dict(t=d['t'],origin=d['origin']),paths|new))
        print('Follow-up prefixes',len(rows),flush=True)
    return rows,dict(counts),h.hexdigest()


def verify(doc):
    old = json.loads(study.OUTPUT.read_text('utf8'))
    study.verify(old)
    require(doc['source']==source() and len(doc['signature'])==64 and
            doc['paired']==old['paired'],'Original results changed')
    for oldset,newset in [*zip(old['routes'],doc['routes'],strict=True),
                          *[(g,doc['groups'][k]) for k,g in old['groups'].items()]]:
        require(set(newset)==set(oldset)|set(ARMS) and all(newset[k]==v for k,v in oldset.items()),
                'Drift in original')
        for k in ARMS:
            b,r = newset['protected'],newset[k]
            study.validate_pair(b,r,r)
            require(r['floor_count']==newset['joint']['floor_count'] and r['missing']==b['missing'] and
                    r['references']==b['references'] and 0<=r['pass3']<=r['pass5']<=r['floor_count'],
                    'Paired support')
    for k in ARMS:
        a = doc['activity'][k]
        require(a['ticks']==14739 and a['gaps']==13,'Activity')
        for key,v in doc['groups']['all'][k].items():
            if not key.endswith('_m'):
                require(v==sum(g[k][key] for g in doc['routes']),'Route sums')


def main():
    before = source()
    rows,info,digest = prepare()
    groups,routes,paired = study.grade(rows)
    doc = dict(source=before,groups=groups,routes=routes,paired=paired,signature=digest,activity=info)
    verify(doc)
    prior.save(OUTPUT,doc)
    for k in ARMS:
        print(k,groups['all'][k],groups['first'][k]['pass5'],groups['beyond10'][k]['pass5'],info[k])


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
