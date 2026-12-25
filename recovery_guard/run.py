"""Train, freeze unlabelled displays and only then score the reused development walks."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from threadpoolctl import threadpool_limits
from altitude_transfer.pressure import require
from recovery_map import replay as prev, study, response
from route_transfer import site17 as site
from tracking.evaluate import evaluate
from tracking.filter import xy
from . import model

HERE = Path(__file__).resolve().parent
SEALED = HERE/'freeze.json'
RESULT = HERE/'aggregate.json'
BASE = model.ARMS[0]


def source():
    return prev.stamp('../recovery_guard/model.py ../recovery_guard/run.py '
                      '../recovery_guard/PLAN.md ../recovery_guard/__init__.py '
                      'study.py aggregate.json coefficients.json response.py replay.py '
                      'controller.py align.py ../route_transfer/online.py '
                      '../route_transfer/site17.py ../route_transfer/evaluate.py '
                      '../tracking/filter.py ../tracking/evaluate.py ../signal_sequence/history.py '
                      '../deep_relock/freeze.json ../floor_response/freeze.json')


def from_existing():
    params = json.loads(response.WEIGHTS.read_text('utf8'))
    require(params['source'] == response.source() and params['outer']['walks']==311
            and params['local']['walks']==25, 'Velocity weights')
    return params['coefficients']['adaptive']


def signature(rows):
    sig = sha256()
    for _,_,d,views,u,v,graph in rows:
        for a in (d['t'],d['origin'],*(views[k] for k in model.ARMS),u.real,u.imag,v.real,v.imag):
            require(not a.flags.writeable,'Unfrozen display')
            sig.update(np.array(a.shape,dtype='<i8').tobytes())
            sig.update(np.rint(np.nan_to_num(a,nan=-1.e7)*1.e6).astype('<i8').tobytes())
    return sig.hexdigest()


def run():
    src = source()
    coef = from_existing()
    index = site.ready()
    groups = {s:site.training(s,index) for s in site.SITES}
    require(sum(map(len, groups.values()))==25, 'Training scope')
    fit = model.learn(groups)
    print('Training complete',fit['landmarks'],fit['pairs'],flush=True)
    atlas = {s:model.train_map(a) for s,a in groups.items()}
    layers = [v for _,g in atlas.values() for v in g.values()]
    seen = Counter(floors=len(layers),nodes=sum(len(v.z) for v in layers),
                   edges=sum(len(v.h) for v in layers))
    result = []
    activity = defaultdict(Counter)
    for (s,i,d,h),(a,j,tm,floor) in zip(prev.base.frozen(),prev.level_screens(),strict=True):
        require((s,i)==(a,j), 'Row order')
        np.testing.assert_array_equal(floor['inertial'],h['previous'])
        w = site.load(s,site.codes(s,'validation')[i],index)
        for k in ('t','origin'):
            np.testing.assert_array_equal(d[k],tm[k])
            np.testing.assert_array_equal(d[k],w[k])
            d[k].setflags(write=False)
        b = np.c_[h['weak'][:,:2],floor['hybrid'][:,2]]
        def pred(n):
            return model.predict(b[:n],model.local.inputs(w,n),atlas[s],fit['weights'],coef)
        paths,u = pred(len(b))
        n = len(b)//2
        truncated,cut = pred(n)
        np.testing.assert_allclose(cut,u[:n],atol=1.e-7,rtol=0.)
        for k,q in paths.items():
            prev.old.validate_display(b,q)
            np.testing.assert_allclose(q[:n],truncated[k],rtol=0.,atol=1.e-7,equal_nan=True)
            q.setflags(write=False)
            activity[k].update(prev.old.activity(b,q))
        v = w['v']
        for x in (b,u,v):
            x.setflags(write=False)
        result.append((s,i,d,{BASE:b, **paths},u,v,atlas[s][1]))
        seen.update(prefixes=1,ticks=len(b))
        print('Frozen prefix',len(result),flush=True)
    require(src==source() and seen['prefixes']==9 and seen['ticks']==14739,'Incomplete replay')
    sealed = dict(source=src,signature=signature(result),fit=fit,counts=seen,activity=dict(activity))
    prev.old.save(SEALED,sealed)
    return result


def diagnosis(c,y,d,b,base,u,v,graph):
    """Only scorer uses post-launch marker times or coordinates."""
    z = xy(y,d['origin'])
    true = z[:,0]+1j*z[:,1]
    ix = d['t'].searchsorted(y[:,0],side='right')-1
    pred = b[:,0]+1j*b[:,1]
    raw,corrected = np.r_[0j,v.cumsum()],np.r_[0j,u.cumsum()]
    for k in 1+np.flatnonzero((base[:,1]==1)&(base[:,0]>10.)):
        dist = abs(true[k]-graph[y[k,3]].z).min(initial=np.inf) if y[k,3] in graph else np.inf
        c['support3' if dist<=3. else 'support5' if dist<=5. else 'outside5'] += 1
        if k==1:
            c['launch'] += 1
        elif y[k,3]!=y[k-1,3]:
            c['level_changed'] += 1
        elif base[k-2,1]!=1:
            c['prior_wrong_floor_or_gap'] += 1
        else:
            prev_error = base[k-2,0]
            c['prior_far' if prev_error>10. else 'prior_mid' if prev_error>5. else 'prior_good'] += 1
            a,j = ix[k-1],ix[k]
            true_step = true[k]-true[k-1]
            bias = pred[a]-true[k-1]
            uncorrected = raw[j+1]-raw[a+1]-true_step
            corrected_err = corrected[j+1]-corrected[a+1]-true_step
            shown = pred[j]-pred[a]-true_step
            for name,err in [('raw',uncorrected),('adaptive',corrected_err),('shown',shown)]:
                c[name+'_within5'] += int(abs(err)<=5.)
                c[name+'_with_prior5'] += int(abs(err+bias)<=5.)
                c[name+'_over10'] += int(abs(err)>10.)
            c['inherited_dominant'] += int(abs(bias)>abs(shown))
            c['same_pair'] += 1


def grade(rows):
    sealed = json.loads(SEALED.read_text('utf8'))
    require(sealed['source']==source() and sealed['signature']==signature(rows),'Output mismatch')
    require([(s,i) for s,i,*_ in rows]==[(s,i) for s in site.SITES
            for i in range(len(site.codes(s,'validation')))], 'Development rows')
    errors = defaultdict(list)
    gyro,multi,order = [],[],[]
    routes = {}
    counts = Counter()
    for s,i,d,views,u,v,graph in rows:
        y = study.truth(s,i)
        key = routes.setdefault((s,study.undirected(study.seq(y))),len(routes))
        order.extend([key]*(len(y)-1))
        gyro.extend([d['gyro']]*(len(y)-1))
        multi.extend([np.any(np.diff(y[:,3])!=0)]*(len(y)-1))
        for k,q in views.items():
            errors[k].append(evaluate(d['t'],q,y,d['origin']))
        diagnosis(counts,y,d,views[BASE],errors[BASE][-1],u,v,graph)
    x = {k:np.vstack(a) for k,a in errors.items()}
    b = x[BASE]
    def group(mask):
        return {k:study.compare(b[mask],v[mask]) for k,v in x.items()}
    first,g,m = b[:,2]==1,np.asarray(gyro,bool),np.asarray(multi,bool)
    masks = dict(all=np.ones(len(g),bool),gyro=g,without=~g,first=first,same=~first,single=~m,multi=m)
    return dict(source=source(),signature=sealed['signature'],diagnosis=dict(counts),
                groups={k:group(mask) for k,mask in masks.items()},
                routes=[group(np.asarray(order)==k) for k in range(len(routes))])


def verify(doc):
    sealed = json.loads(SEALED.read_text('utf8'))
    require(sealed['source']==doc['source']==source() and sealed['signature']==doc['signature']
            and sealed['counts']['prefixes']==9 and sealed['counts']['ticks']==14739
            and set(sealed['activity'])==set(model.ARMS[1:]),'Invalid freeze')
    ref = json.loads(study.OUTPUT.read_text('utf8'))
    study.verify(ref)
    dc = Counter(doc['diagnosis'])
    require(dc['support3']+dc['support5']+dc['outside5']==26 and
            dc['launch']+dc['level_changed']+dc['prior_wrong_floor_or_gap']+dc['same_pair']==26 and
            dc['prior_far']+dc['prior_mid']+dc['prior_good']==dc['same_pair'],'Attribution')
    groups = doc['groups']
    for a,b in zip([*ref['groups'].values(),*ref['routes']],
                   [*groups.values(),*doc['routes']],strict=True):
        require(set(b)==set(model.ARMS) and a[BASE]==b[BASE],'Control changed')
    for name in model.ARMS[1:]:
        def adapt(obj):
            return {k:obj[BASE if k==BASE else name] for k in study.controller.ARMS}
        study.verify(dict(source=ref['source'],groups={k:adapt(g) for k,g in groups.items()},
                          routes=[adapt(g) for g in doc['routes']]))


def main():
    with threadpool_limits(limits=1):
        rows = run()
        doc = grade(rows)
        verify(doc)
        prev.old.save(RESULT,doc)
        print(doc['diagnosis'])
        for name,r in doc['groups']['all'].items():
            print(name,r)


if __name__ == '__main__':
    main()
