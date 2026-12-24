"""Freeze time-aligned layer-only alternatives before opening references."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from altitude_transfer.pressure import require,switches
from level_online import fit as previous
from level_trace import model as trace
from turn_register import pace
from . import controller,evidence,fit

FREEZE = fit.HERE/'freeze.json'
site = fit.site


def source():
    return fit.source()|fit.stamp('weights.json controller.py replay.py ../level_online/weights.json '
                 '../turn_register/pace.py ../turn_register/pace.json ../turn_register/cache.py '
                 '../turn_register/inputs.json')


def books(index):
    result = {}
    for s in site.SITES:
        rows = site.training(s,index)
        levels = trace.topology(rows)[0]
        if len(levels)==1:
            result[s] = dict(profile=(levels,np.zeros(1),0),links=[])
        else:
            result[s] = evidence.atlas(rows,fit.raw_training(s))
    return result


def compute(w,raw,b,book,weights):
    require(set(w)==site.QUERY and not {'POSI','mark','z'}&set(w),'Missing scrub')
    obs,sensors = evidence.restrict(w,raw,len(b))
    start = w['start'][3]
    if len(book['profile'][0])==1:
        x,live = None,None
    else:
        x,live = evidence.features(obs,sensors,start,book)
    views,aux,hidden = controller.run(b,start,book,x,live,weights)
    return views,aux,hidden


def signature(rows):
    h = sha256()
    for _,_,d,v in rows:
        for arr in [d['t'],d['origin'],d['aux'],*[v[k] for k in controller.ARMS]]:
            h.update(np.array(arr.shape,dtype='<i8').tobytes())
            h.update(np.nan_to_num(arr,nan=-1.e9).astype('<f8').tobytes())
    return h.hexdigest()


def verify(doc):
    require(doc['source']==source() and len(doc['signature'])==64 and
            doc['counts']['prefixes']==doc['counts']['walks']==9 and
            doc['counts']['ticks']==14739 and doc['counts']['gaps']==13 and
            doc['counts']['multi']==6 and doc['counts']['pressure']==5,'Unexpected input')
    require(fit.load()['dimension']==106 and set(doc['activity'])==set(controller.ARMS),
            'Changed fit or arms')
    for v in doc['activity'].values():
        require(0<=v['returns10']<=v['switches'] and 0<=v['changed']<=14739,'Activity')
    base = doc['activity']['inertial']
    require(base==dict(changed=0,switches=109,returns10=53),'Baseline floor stream')


def prepare():
    before = source()
    weights = dict(arrival=fit.load(),online=previous.load()['online'])
    index = site.ready()
    maps = books(index)
    rows = []
    counts = Counter()
    activity = {k:Counter() for k in controller.ARMS}
    for s,i,d,candidates in pace.frozen():
        b = candidates['inertial']
        code = site.codes(s,'validation')[i]
        w = site.load(s,code,index)
        np.testing.assert_array_equal(d['t'],w['t'])
        np.testing.assert_array_equal(d['origin'],w['origin'])
        # The allowlist in this reader selects only PRES, ACCE, GYRO.
        raw = previous.sensors(s,'validation',code)
        current,aux,internals = compute(w,raw,b,maps[s],weights)
        n = len(b)//2
        early,a0,x0 = compute(w,raw,b[:n],maps[s],weights)
        np.testing.assert_array_equal(aux[:n],a0)
        np.testing.assert_array_equal(internals[:n],x0)
        levels = maps[s]['profile'][0]
        good = np.isfinite(b).all(1)
        gaps = ~good
        for k,v in current.items():
            np.testing.assert_array_equal(v[:n],early[k])
            np.testing.assert_array_equal(v[:,:2],b[:,:2])
            np.testing.assert_array_equal(np.isfinite(v),np.isfinite(b))
            np.testing.assert_array_equal(v[0],b[0])
            require(np.isin(v[good,2],levels).all(),'Unsupported level')
            v.setflags(write=False)
            activity[k].update(switches(v[:,2]))
            activity[k].update(changed=int((good&(v[:,2]!=b[:,2])).sum()))
        aux.setflags(write=False)
        has = len(raw['PRES'])>0
        multi = len(levels)>1
        counts.update(prefixes=1,walks=1,ticks=len(b),gaps=int(gaps.sum()),pressure=int(has),
                      multi=int(multi),provisional=int((np.isfinite(aux)&gaps).sum()))
        rows.append((s,i,dict(t=d['t'],origin=d['origin'],multi=multi,pressure=has,aux=aux),current))
        print('Prefix checked',len(rows),flush=True)
    doc = dict(source=before,signature=signature(rows),counts=counts,activity=activity)
    verify(doc)
    previous.freeze(FREEZE,doc)
    return rows


def frozen():
    """Build from approved local inputs. No development labels needed."""
    return iter(prepare())


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        prepare()
