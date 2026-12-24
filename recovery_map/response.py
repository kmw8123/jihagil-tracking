"""Train velocity-response corrections on public survey segments only."""
from collections import Counter,defaultdict
import json
from hashlib import sha256
import numpy as np
from altitude_transfer.pressure import require
from signal_sequence import prepare
from route_transfer.evaluate import truth
from tracking.filter import xy
from . import study,replay,coast

SIZES = dict(speed=3,response=9,adaptive=16,other=16)
WEIGHTS = replay.HERE/'coefficients.json'
OUTPUT = replay.HERE/'response.json'


def source():
    return coast.source()|replay.stamp('coast.json RESPONSE.md response.py ../signal_sequence/prepare.py '
                                      '../tracking/filter.py ../slot_signal/extract.py')


def features(w):
    t,v = w['t'],w['v']
    require(len(v)==len(t) and np.all(abs(np.diff(t)-.5)<1.e-6) and np.isfinite(v).all(),
            'Irregular clock')
    i = np.arange(len(t))
    mag = np.linalg.norm(w['mag'][:,:3],axis=1)
    valid = w['valid'].astype(bool)
    def avg(x):
        s = np.r_[0.,x.cumsum()]
        k = (i-19).clip(min=0)
        return (s[i+1]-s[k])/(i+1-k)
    norm = abs(v)
    fast = np.clip((norm-.50)/.30,-1.,1.)
    cols = [v,v*fast,v*fast**2]
    for lag in (1,2,4,6,10,16):
        cols.append(v-v[(i-lag).clip(min=0)])
    use = w['kind']==0
    scans = w['time'][use]
    age = w['age'][use]
    fresh = delay = np.zeros(len(t))
    if len(scans):
        require((np.diff(scans)>=0).all(),'Scan order')
        u,idx = np.unique(scans,return_index=True)
        ages = np.add.reduceat(age.astype(float),idx)/np.diff(np.r_[idx,len(age)])
        k = np.searchsorted(u,t,side='right')-1
        fresh = np.where(k>=0,np.clip(1.-(t-u[k.clip(min=0)])/4.,0.,1.),0.)
        delay = fresh*np.clip(ages[k.clip(min=0)],0.,2.)
    mean = avg(norm)
    cols.extend([v*(mean-.45),v*abs(avg(v))/np.maximum(.1,mean),v*avg(valid),
                 v*avg(valid*np.tanh((mag-50.)/25.)),v*fresh,v*delay,(v-v[(i-2).clip(min=0)])*delay])
    x = np.column_stack(cols)
    require(np.isfinite(x).all() and x.shape==(len(v),16),'Feature schema')
    return x


def intervals(t,mark):
    cuts = np.searchsorted(t,mark[:,0],side='right')
    ok = (np.diff(cuts)>0)&(np.diff(mark[:,3])==0)&(mark[1:,0]<=t[-1]+.501)
    return cuts,ok


def totals(x,cuts,ok):
    c = np.cumsum(x,axis=0)
    return np.diff(np.concatenate([np.zeros_like(c[:1]),c])[cuts],axis=0)[ok]


def samples(rows):
    x,y = [],[]
    count = Counter()
    for w in rows:
        cuts,ok = intervals(w['t'],w['mark'])
        x.append(totals(features(w),cuts,ok))
        y.append(np.diff(w['z'])[ok])
        count.update(walks=1,ticks=len(w['v']),same=int(ok.sum()),all=len(ok))
    return np.vstack(x),np.concatenate(y),count


def solve(x,y,weight):
    # Regularise towards the identity. Complex coefficients rotate together with the axes.
    err = y-x[:,0]
    a = np.zeros(x.shape[1],complex)
    for _ in range(7):
        w = weight*np.minimum(1.,3./np.maximum(.01,abs(err-x@a)))
        h = x.conj().T*w
        a = np.linalg.solve(h@x+np.eye(len(a))*160.,h@err)
    a[0] += 1.
    return a


def fit():
    src = source()
    files = prepare.ready()
    app = replay.old.site
    index = app.ready()
    x,y,outer = samples(w for yr in prepare.YEARS for w in prepare.train(yr,files))
    u,v,local = samples(w for s in app.SITES for w in app.training(s,index))
    require(outer['walks']==311 and local['walks']==25,'Survey count')
    coef = {}
    for k,d in SIZES.items():
        if k=='other':
            a = solve(x[:,:d],y,np.ones(len(y)))
        else:
            w = np.r_[np.ones(len(y)),np.full(len(v),len(y)/len(v))]
            a = solve(np.vstack([x,u])[:,:d],np.r_[y,v],w)
        coef[k] = np.c_[a.real,a.imag].round(12).tolist()
    require(src==source(),'Changed code')
    doc = dict(source=src,outer=outer,local=local,coefficients=coef)
    replay.old.save(WEIGHTS,doc)
    return doc


def predict(b,w,coef):
    require(set(w)==set(replay.align.local.FIELDS),'Live inputs only')
    x = features(w)
    velocities = {'light':w['v']}
    for name,d in SIZES.items():
        a = np.asarray(coef[name])
        require(a.shape==(d,2) and np.isfinite(a).all(),'Model')
        q = x[:,:d]@(a[:,0]+1j*a[:,1])
        velocities[name] = q/np.maximum(1.,abs(q)/1.5)
    paths = {k:coast.predict(b,v)['light'] for k,v in velocities.items()}
    return velocities,paths


def segment_grade(rows,curves):
    errors = defaultdict(list)
    for (s,i,d,_),velocities in zip(rows,curves,strict=True):
        y = truth(s,i)
        pt = xy(y,d['origin'])
        z = np.diff(pt[:,0]+1j*pt[:,1])
        cuts,ok = intervals(d['t'],y)
        for k,v in velocities.items():
            errors[k].append(abs(totals(v,cuts,ok)-z[ok]))
    out = {}
    for k,parts in errors.items():
        e = np.concatenate(parts)
        out[k] = dict(segments=len(e),mean=round(float(e.mean()),4),
                      median=round(float(np.median(e)),4),p90=round(float(np.percentile(e,90)),4),
                      within3=int((e<=3.).sum()),within5=int((e<=5.).sum()))
    return out


def verify(doc):
    prior = json.loads(coast.OUTPUT.read_text('utf8'))
    coast.verify(prior)
    params = json.loads(WEIGHTS.read_text('utf8'))
    require(doc['source']==source()|replay.stamp('coefficients.json') and params['source']==source()
            and params['outer']['walks']==311 and params['local']['walks']==25
            and len(doc['signature'])==64 and doc['prefixes']==9,'Source')
    require(set(doc['segments'])==set(SIZES)|{'light'} and
            len({v['segments'] for v in doc['segments'].values()})==1,'Segment count')
    for k in SIZES:
        def swap(section):
            return {m:section[k if m=='votes' else m] for m in study.controller.ARMS}
        study.verify(dict(source=study.source(),groups={n:swap(g) for n,g in doc['groups'].items()},
                          routes=[swap(g) for g in doc['routes']]))
    for a,b in zip([*prior['groups'].values(),*prior['routes']],
                   [*doc['groups'].values(),*doc['routes']],strict=True):
        require(set(b)==set(study.controller.ARMS)|set(SIZES)|{'light'} and
                all(a[k]==b[k] for k in (*study.controller.ARMS,'light')),'Baseline')


def main():
    params = fit()
    src = params['source']|replay.stamp('coefficients.json')
    rows = replay.prepare()
    site = replay.old.site
    index = site.ready()
    curves = []
    sig = sha256()
    for s,i,d,paths in rows:
        w = site.load(s,site.codes(s,'validation')[i],index)
        b = paths['weak_hybrid']
        np.testing.assert_array_equal(w['t'],d['t'])
        def run(n):
            return predict(b[:n],replay.align.local.inputs(w,n),params['coefficients'])
        v,p = run(len(b))
        n = len(b)//2
        vs,ps = run(n)
        for k,q in p.items():
            replay.old.validate_display(b,q)
            np.testing.assert_allclose(v[k][:n],vs[k],atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(q[:n],ps[k],atol=1.e-7,rtol=0.,equal_nan=True)
            for a in (v[k].real,v[k].imag,q):
                sig.update(np.rint(np.nan_to_num(a,nan=-1.e7)*1.e6).astype('<i8').tobytes())
            q.setflags(write=False)
            v[k].setflags(write=False)
            paths[k] = q
        curves.append(v)
    frozen = sig.hexdigest()
    groups,routes = study.grade(rows)
    segments = segment_grade(rows,curves)
    doc = dict(source=src,signature=frozen,prefixes=len(rows),groups=groups,routes=routes,segments=segments)
    verify(doc)
    replay.old.save(OUTPUT,doc)
    for k in segments:
        print(k,segments[k],groups['all'][k])


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
