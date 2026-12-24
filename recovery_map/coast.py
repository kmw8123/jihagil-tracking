"""Secondary development analysis, after observing the registration comparison."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import warnings
import numpy as np
from altitude_transfer.pressure import require
from . import study,replay,controller

OUTPUT = replay.HERE/'coast.json'
ARMS = ('light','coast','coherent','abrupt','stalled')


def predict(b,v):
    require(len(b)==len(v)>0 and np.isfinite(v).all(),'Invalid movement')
    z = b[:,0]+1j*b[:,1]
    t = np.arange(len(z))
    reset = np.r_[True,np.diff(b[:,2])!=0]|~np.isfinite(z)
    start = np.maximum.accumulate(np.where(reset,t,0))
    js = t[:,None]-[4,8,12,16,20,28]
    ok = js>=start[:,None]
    idx = js.clip(min=0)
    u = v.cumsum()
    step = u[:,None]-u[idx]
    cloud = np.where(ok,z[idx]+step-z[:,None],np.nan+1j*np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        center = np.nanmedian(cloud.real,axis=1)+1j*np.nanmedian(cloud.imag,axis=1)
        spread = np.nanmedian(abs(cloud-center[:,None]),axis=1)
    center = np.nan_to_num(center)
    trust = np.minimum(1.,np.sum(ok,axis=1)/3.)
    norm = lambda a: np.clip(a,0.,1.)
    coherent = norm((3.5-np.nan_to_num(spread))/2.5)
    abrupt = norm((abs(center)-3.)/3.)
    slow = norm(((abs(step)-abs(z[:,None]-z[idx]))-1.)/3.)
    stalled = np.max(np.where(ok,slow,0.),axis=1)
    out = {}
    factors = (.30,.65,.80*coherent,.85*abrupt,.85*stalled)
    for k,gain in zip(ARMS,factors,strict=True):
        new = z+center*gain*trust
        out[k] = controller.show(b,np.c_[new.real,new.imag,b[:,2]])
    return out


def source():
    return study.source()|replay.stamp('coast.py COAST.md aggregate.json')


def verify(doc):
    ref = json.loads(study.OUTPUT.read_text('utf8'))
    study.verify(ref)
    require(doc['source']==source() and doc['prefixes']==9 and
            len(doc['signature'])==64 and set(doc['activity'])==set(ARMS),'Source')
    # Apply identical accounting checks independently for each new arm.
    for arm in ARMS:
        def slice_of(group):
            return {k:group[arm if k=='votes' else k] for k in controller.ARMS}
        study.verify(dict(source=ref['source'],groups={k:slice_of(g) for k,g in doc['groups'].items()},
                          routes=[slice_of(g) for g in doc['routes']]))
    for a,b in zip([*ref['groups'].values(),*ref['routes']],
                   [*doc['groups'].values(),*doc['routes']],strict=True):
        require(all(b[k]==v for k,v in a.items()) and set(b)==set(a)|set(ARMS),'Reference changed')


def main():
    before = source()
    rows = replay.prepare()
    site = replay.old.site
    index = site.ready()
    digest = sha256()
    stats = defaultdict(Counter)
    for s,i,d,paths in rows:
        w = site.load(s,site.codes(s,'validation')[i],index)
        b = paths['weak_hybrid']
        v = replay.align.local.inputs(w,len(b))['v']
        np.testing.assert_array_equal(w['t'],d['t'])
        n = len(b)//2
        early = predict(b[:n],v[:n])
        for k,q in predict(b,v).items():
            replay.old.validate_display(b,q)
            np.testing.assert_allclose(q[:n],early[k],atol=1.e-7,rtol=0.,equal_nan=True)
            digest.update(np.rint(np.nan_to_num(q,nan=-1.e7)*1.e6).astype('<i8').tobytes())
            q.setflags(write=False)
            paths[k] = q
            stats[k].update(replay.old.activity(b,q))
    frozen = digest.hexdigest()
    groups,routes = study.grade(rows)
    doc = dict(source=before,prefixes=len(rows),activity=dict(stats),signature=frozen,
               groups=groups,routes=routes)
    verify(doc)
    replay.old.save(OUTPUT,doc)
    for k in ARMS:
        print(k,groups['all'][k])


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
