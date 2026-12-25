"""Independent same-floor evidence accumulator for the prespecified REENTRY comparison."""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits
from . import model as m, run as job, attribution as audit


OUT = job.HERE/'reentry.json'
SEAL = job.HERE/'reentry_freeze.json'


def source():
    return audit.source() | job.prev.stamp('../recovery_guard/REENTRY.md '
            '../recovery_guard/reentry.py ../recovery_guard/attribution.json')


def advance(layer, previous, emission, step):
    """No current, past or initial screen coordinates are available here."""
    uniform = 1./len(layer.z)
    if previous is None:
        prior = uniform
    else:
        cost = .5*(abs(layer.delta-step)/.78)**2 + .16*(layer.length-abs(step))**2
        k = np.exp(-cost)
        norm = np.bincount(layer.h,k,minlength=len(previous))
        flow = np.bincount(layer.k,(previous/norm)[layer.h]*k,minlength=len(previous))
        prior = .97*flow + .03*uniform
    score = prior * np.exp(.36*np.clip(emission,-5.,5.))
    return score/score.sum()


def independent(w,levels,book,fit,coef):
    job.require(set(w)==set(m.local.FIELDS) and len(levels)==len(w['t']) and
                levels.ndim==1,'Only levels and sensors')
    keys,layers = book
    x = m.obs(w,keys)
    a = np.asarray(coef)
    u = m.response.features(w) @ (a[:,0]+1j*a[:,1])
    u = u/np.maximum(1.,abs(u)/1.5)
    last = None
    out = []
    for i,level in enumerate(levels):
        if not np.isfinite(level) or level not in layers:
            last = None
            out.append(None)
            continue
        if last!=level:
            prior, count, run = None,0,0
            last = level
            layer = layers[level]
        if count%2==0:
            e = fit[0]+m.evidence(layer,x,i) @ fit[1:]
            step = None if count==0 else u[i-1]+u[i]
            prior = advance(layer,prior,e,step)
            prior.setflags(write=False)
            z, trust = m.display(layer,prior)
            run = run+1 if count>0 and abs(old-z)<3. else 1
            obs = int(e.argmax())
        else:
            z += u[i]
        old = z
        strength = .70*trust*min(1.,max(0.,(run-2)/4.))
        out.append((layer.z,prior,z,strength,obs))
        count += 1
    return out


def predict(w,b,book,fit,coef):
    levels = np.where(np.isfinite(b).all(axis=1),b[:,2],np.nan)
    out = independent(w,levels,book,fit,coef)
    proposal = b.copy()
    for i,state in enumerate(out):
        if state is not None:
            _,_,z,strength,_ = state
            here = complex(*b[i,:2])
            d = here + strength*m.cap(z-here,22.)
            proposal[i,:2] = d.real,d.imag
    return out,m.controller.show(b,proposal)


def assert_same(left,right):
    for a,b in zip(left,right,strict=True):
        if a is None or b is None:
            job.require(a is b,'Changed availability')
        else:
            for i in (1,2,3,4):
                np.testing.assert_allclose(a[i],b[i],atol=1.e-7,rtol=0.)


def replay():
    src = source()
    fit = np.asarray(json.loads(job.SEALED.read_text('utf8'))['fit']['weights'])
    job.verify(json.loads(job.RESULT.read_text('utf8')))
    audit.verify(json.loads(audit.OUT.read_text('utf8')))
    index = job.site.ready()
    coef = job.from_existing()
    atlas,items = {},[]
    digest = sha256()
    for (s,i,d,h),(a,j,tm,floor) in zip(job.prev.base.frozen(),job.prev.level_screens(),strict=True):
        job.require((s,i)==(a,j),'Order')
        np.testing.assert_array_equal(h['previous'],floor['inertial'])
        if s not in atlas:
            atlas[s] = m.train_map(job.site.training(s,index))
        w = job.site.load(s,job.site.codes(s,'validation')[i],index)
        for k in ('t','origin'):
            np.testing.assert_array_equal(d[k],tm[k])
            np.testing.assert_array_equal(d[k],w[k])
        b = np.c_[h['weak'][:,:2],floor['hybrid'][:,2]]
        length = len(b)//2
        def run(base):
            return predict(m.local.inputs(w,len(base)),base,atlas[s],fit,coef)
        out,q = run(b)
        partial,cut = run(b[:length])
        changed = b.copy()
        changed[:,:2] += [31.,-17.]
        altered,_ = run(changed)
        assert_same(out,altered)
        assert_same(out[:length],partial)
        np.testing.assert_allclose(q[:length],cut,rtol=0.,atol=1.e-7,equal_nan=True)
        job.prev.old.validate_display(b,q)
        mark = np.array([[z[2].real,z[2].imag,z[3],z[4]] if z else [np.nan]*4 for z in out])
        for arr in (b,q,mark):
            arr.setflags(write=False)
            digest.update(np.rint(np.nan_to_num(arr,nan=-1.e7)*1.e6).astype('<i8').tobytes())
        items.append((s,i,d,b,q,out))
        print('Frozen',len(items),flush=True)
    job.require(len(items)==9 and src==source(),'Incomplete replay')
    seal = dict(source=src,signature=digest.hexdigest(),prefixes=len(items),
                shifts=len(items),ticks=sum(len(t[3]) for t in items))
    job.prev.old.save(SEAL,seal)
    return seal,items


def grade(seal,rows):
    job.require(seal==json.loads(SEAL.read_text('utf8')) and seal['source']==source()
        and all(not b.flags.writeable and not q.flags.writeable for _,_,_,b,q,_ in rows),'Seal')
    parts = defaultdict(list)
    for s,i,d,b,q,_ in rows:
        y = job.study.truth(s,i)
        a = job.evaluate(d['t'],b,y,d['origin'])
        r = job.evaluate(d['t'],q,y,d['origin'])
        for g in ('all','multi' if np.any(np.diff(y[:,3])) else 'single'):
            parts[g].append((a,r))
    groups = {k:job.study.compare(*[np.vstack(v) for v in zip(*pairs)]) for k,pairs in parts.items()}
    # audit.evaluate includes a fixed comparison against the original adaptive displays.
    # Recompute just its marker summaries here without modifying that invariant.
    strata = {}
    for key,lo,hi in [('near',-1.,5.),('mid',5.,10.),('far',10.,np.inf)]:
        fields = 'points support5 emission5 posterior5 centre5 mass_under_one_percent mass_over_half engaged engaged_wrong10 final5'
        c = dict.fromkeys(fields.split(),0)
        for (s,i,d,b,q,out),(a,r) in zip(rows,parts['all'],strict=True):
            y = job.study.truth(s,i)
            xy = job.xy(y,d['origin'])
            z = xy[:,0]+1j*xy[:,1]
            ix = d['t'].searchsorted(y[:,0],side='right')-1
            for k in np.flatnonzero((a[:,1]==1)&(a[:,0]>lo)&(a[:,0]<=hi)):
                c['points'] += 1
                state = out[ix[k+1]]
                if state is None:
                    continue
                nodes,p,centre,strength,obs = state
                dist = abs(nodes-z[k+1])
                mass = p[dist<=5.].sum()
                c['support5'] += int(dist.min()<=5.)
                c['emission5'] += int(dist[obs]<=5.)
                c['posterior5'] += int(dist[p.argmax()]<=5.)
                c['centre5'] += int(abs(centre-z[k+1])<=5.)
                c['mass_under_one_percent'] += int(mass<.01)
                c['mass_over_half'] += int(mass>=.5)
                c['engaged'] += int(strength>0.)
                c['engaged_wrong10'] += int(strength>0. and abs(centre-z[k+1])>10.)
                c['final5'] += int(r[k,0]<=5.)
        strata[key] = c
    return dict(seal=seal,groups=groups,strata=strata)


def verify(doc):
    seal = json.loads(SEAL.read_text('utf8'))
    job.require(doc['seal']==seal and seal['source']==source() and len(seal['signature'])==64
                and seal['prefixes']==seal['shifts']==9 and seal['ticks']==14739,'Coverage')
    reference = json.loads(audit.OUT.read_text('utf8'))['groups']
    prior = json.loads(job.RESULT.read_text('utf8'))['groups']
    g = doc['groups']
    strata = doc['strata']
    for k in ('near','mid','far'):
        a = strata[k]
        job.require(all(a[n]==reference[k][n] for n in ('points','support5','emission5')) and
                    a['engaged_wrong10']<=a['engaged']<=a['points'] and
                    a['mass_under_one_percent']+a['mass_over_half']<=a['points'],'Changed observations')
    job.require(sum(v['final5'] for v in strata.values())==g['all']['pass5']
            and strata['far']['final5']==g['all']['recovered'],'Recovered')
    for k in ('all','single','multi'):
        row = g[k]
        ref = prior[k][job.BASE]
        job.require(all(row[n]==ref[n] for n in ('points','missing','floor','old_far'))
              and row['stayed']+row['introduced']==row['over10']
              and row['recovered']+row['reduced']+row['stayed']==ref['over10'],'Drift')
        for radius in ('3','5'):
            job.require(row['pass'+radius]==ref['pass'+radius]+row['gain'+radius]-row['loss'+radius],
                    'Pairing')
    for k,v in g['all'].items():
        if type(v) is int:
            job.require(v==g['single'][k]+g['multi'][k],'Totals')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        doc = grade(*replay())
        verify(doc)
        job.prev.old.save(OUT,doc)
        print(doc['groups'])
        print(doc['strata'])
