"""Blind IPIN 2017 replay. No access to scoring references."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from altitude_transfer.pressure import require,switches
from local_radio17 import model,study as prior
from route_transfer import site17 as site
from temporal_vote import landing
from . import filter

HERE = Path(__file__).resolve().parent
FREEZE = HERE/'freeze.json'
ARMS = ('protected','fused',*filter.ARMS)


def stamp(files):
    return {p:sha256((HERE/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files.split()}


def source():
    return stamp('filter.py replay.py PLAN.md ../local_radio17/study.py ../local_radio17/model.py '
                 '../local_radio17/training.json ../route_transfer/site17.py ../temporal_vote/landing.py '
                 '../temporal_vote/landing-freeze.json ../temporal_vote/combine.py ../signal_sequence/history.py '
                 '../survey_reverse/train.py ../corridor_posterior/evaluate.py ../yaw_anchor/motion.py '
                 '../altitude_transfer/pressure.py ../route_transfer/evaluate.py')


def train():
    index = site.ready()
    groups = {s:site.training(s,index) for s in site.SITES}
    old,info = model.train(groups)
    ref = json.loads(prior.WEIGHTS.read_text('utf8'))
    require(prior.source()==ref['source'] and all(info[k]==ref[k] for k in info),'Changed training set')
    nets,details = filter.train(groups,old)
    require(details['observations']==3102 and details['points']==298,'Joint fit coverage')
    return index,nets,old,dict(**info,**details)


def run(w,b,net,old):
    obs = model.inputs(w,len(b))
    offsets = model.estimate(obs,b,old)['fused']
    paths,internal = filter.infer(obs,b,net)
    return dict(protected=b,fused=model.display(b,offsets)[0],**paths),internal


def signature(rows):
    h = sha256()
    for _,_,_,paths in rows:
        for method in ARMS:
            a = np.nan_to_num(paths[method],nan=-1.e6)
            h.update(np.array(a.shape,dtype='<i8').tobytes())
            h.update(np.rint(a*1.e6).astype('<i8').tobytes())
    return h.hexdigest()


def prepare():
    before = source()
    index,nets,old,info = train()
    print('Survey fit checked',info['counts'],flush=True)
    activity = defaultdict(Counter)
    rows = []
    for s,i,d,paths in landing.frozen():
        w = site.load(s,site.codes(s,'validation')[i],index)
        require(set(w)==site.QUERY,'Scrubbed stream required')
        np.testing.assert_array_equal(d['t'],w['t'])
        np.testing.assert_allclose(d['origin'],w['origin'],atol=1.e-7,rtol=0.)
        b = paths['protected']
        n = len(b)//2
        views,full = run(w,b,nets[s],old[s])
        early,half = run(w,b[:n],nets[s],old[s])
        for x,y in zip(full,half,strict=True):
            np.testing.assert_allclose(x[:n],y,atol=1.e-8,rtol=0.)
        require(set(views)==set(ARMS),'Arms')
        for k,a in views.items():
            np.testing.assert_allclose(a[:n],early[k],atol=1.e-7,rtol=0.,equal_nan=True)
            np.testing.assert_array_equal(a[0],b[0])
            ref = b.copy()
            if k in ('joint','steady'):
                ref[:,2] = a[:,2]
            np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
            prior.validate_display(ref,a)
            a.setflags(write=False)
            # The legacy XY audit requires identical levels. The unmodified b
            # still governs missing fixes, first point and changed-level counts.
            activity[k].update(prior.activity(ref,a))
            activity[k].update(switches(a[:,2]))
            activity[k].update(level_updates=int((np.isfinite(b[:,2])&(b[:,2]!=a[:,2])).sum()),
                               shifts_over5=int((np.linalg.norm(a[:,:2]-b[:,:2],axis=1)>5.).sum()))
        np.testing.assert_array_equal(views['steady'][:,2],views['joint'][:,2])
        rows.append((s,i,dict(origin=d['origin'],t=d['t']),views))
        print('Verified prefixes',len(rows),flush=True)
    cred = dict(source=before,training=info,prefix_checks=len(rows),signature=signature(rows),activity=dict(activity))
    verify(cred)
    prior.save(FREEZE,cred)
    return rows


def verify(doc):
    require(doc['source']==source() and doc['prefix_checks']==9 and len(doc['signature'])==64,
            'Changed fit or prefix scope')
    training = doc['training']
    require(training['counts']['surveys']==25 and training['counts']['measured']==1551 and
            len(training['hash_numeric'])==64 and training['points']==298 and
            training['observations']==3102,'Training')
    a = doc['activity']
    require(set(a)==set(ARMS),'Methods')
    for k,status in a.items():
        require(status['ticks']==14739 and status['gaps']==13 and
                0<=status['returns10']<=status['switches'] and
                0<=status['shifts_over5']<=status['changed'],'Display activity')
        if k not in ('joint','steady'):
            require(status['level_updates']==0 and status['switches']==85 and
                    status['returns10']==29,'Protected floors')
    for name in ('level_updates','switches','returns10'):
        require(a['joint'][name]==a['steady'][name],'Inconsistent floor display')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        prepare()
