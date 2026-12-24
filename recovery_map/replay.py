"""Unlabelled local sensor only. All measured trajectories stay in memory."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from altitude_transfer.pressure import require
from floor_response import frozen as level_screens
from deep_relock import replay as base
from local_radio17 import study as old
from . import align,controller

HERE = Path(__file__).resolve().parent
FREEZE = HERE/'freeze.json'


def stamp(names):
    return {name:sha256((HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for name in names.split()}


def source():
    return stamp('align.py controller.py replay.py PLAN.md ../deep_relock/replay.py '
                 '../deep_relock/freeze.json ../deep_relock/model.py ../floor_response/__init__.py '
                 '../floor_response/freeze.json ../floor_response/replay.py ../signal_sequence/history.py '
                 '../survey_reverse/train.py ../local_radio17/model.py ../local_radio17/study.py '
                 '../sequence_match/samples.py ../route_transfer/online.py ../route_transfer/site17.py '
                 '../route_evidence/motion.py ../yaw_anchor/motion.py ../corridor_posterior/evaluate.py')


def signature(rows):
    h = sha256()
    for _,_,d,paths in rows:
        for a in (d['t'],d['origin'],*[paths[k] for k in controller.ARMS]):
            h.update(np.array(a.shape,dtype='<i8').tobytes())
            h.update(np.rint(np.nan_to_num(a,nan=-1.e7)*1.e6).astype('<i8').tobytes())
    return h.hexdigest()


def verify(doc):
    require(doc['source']==source() and len(doc['signature'])==64 and
            doc['counts']['train']==25 and doc['counts']['prefixes']==9 and
            doc['counts']['ticks']==14739 and set(doc['activity'])==set(controller.ARMS),'Source or scope')
    for a in doc['activity'].values():
        require(a['ticks']==14739 and a['gaps']==13 and 0<=a['over5']<=a['changed']<=14739,'Activity')


def prepare(verbose=False):
    before = source()
    manifest = old.site.ready()
    totals = Counter()
    activity = defaultdict(Counter)
    banks = {}
    rows = []
    for (s,i,d,h),(a,j,time,floors) in zip(base.frozen(),level_screens(),strict=True):
        require((s,i)==(a,j),'Different input order')
        np.testing.assert_array_equal(floors['inertial'],h['previous'])
        for k in ('t','origin'):
            np.testing.assert_array_equal(d[k],time[k])
        b = np.c_[h['weak'][:,:2],floors['hybrid'][:,2]]
        if s not in banks:
            train = old.site.training(s,manifest)
            banks[s] = align.train(train)
            bank = banks[s]
            totals.update(train=len(train),orientation_rows=len(bank['floor']),
                          supported_rows=int(np.isfinite(bank['floor']).sum()))
        w = old.site.load(s,old.site.codes(s,'validation')[i],manifest)
        np.testing.assert_array_equal(d['t'],w['t'])
        def predict(n):
            obs = align.local.inputs(w,n)
            p,trust = align.match(obs,b[:n],banks[s])
            return p,trust,controller.predict(b[:n],obs['v'],h['aligned'][:n],p,trust)
        p,trust,paths = predict(len(b))
        n = len(b)//2
        cut,short,early = predict(n)
        np.testing.assert_allclose(p[:len(cut)],cut,atol=1.e-7,rtol=0.,equal_nan=True)
        np.testing.assert_allclose(trust[:len(short)],short,atol=1.e-7,rtol=0.)
        for k,v in paths.items():
            old.validate_display(b,v)
            np.testing.assert_allclose(v[:n],early[k],atol=1.e-7,rtol=0.,equal_nan=True)
            v.setflags(write=False)
            activity[k].update(old.activity(b,v))
            activity[k].update(over5=int((np.linalg.norm(b[:,:2]-v[:,:2],axis=1)>5.).sum()))
        rows.append((s,i,d,paths))
        totals.update(prefixes=1,ticks=len(b),proposed=int((trust>0).sum()))
        if verbose:
            print('Checked prefixes',len(rows),flush=True)
    doc = dict(source=before,signature=signature(rows),counts=totals,activity=dict(activity))
    verify(doc)
    old.save(FREEZE,doc)
    return rows


def frozen():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        rows = prepare()
    yield from rows
