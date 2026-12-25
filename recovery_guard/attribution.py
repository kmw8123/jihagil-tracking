"""Post hoc attribution for the preregistered adaptive arm. No adjustment to displays."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import model as m, run as job

OUT = job.HERE/'attribution.json'


def source():
    return job.source() | job.prev.stamp('../recovery_guard/attribution.py '
        '../recovery_guard/aggregate.json ../recovery_guard/freeze.json')


def snapshots(w,b,book,fit,coef):
    keys,layers = book
    x = m.obs(w,keys)
    a = np.asarray(coef)
    u = m.response.features(w) @ (a[:,0]+1j*a[:,1])
    u = u/np.maximum(1.,abs(u)/1.5)
    prior = None
    last = None
    run = 0
    proposal = b.copy()
    out = []
    for i,row in enumerate(b):
        if not np.isfinite(row).all() or row[2] not in layers:
            last = None
            out.append(None)
            continue
        if last!=row[2]:
            prior, count, run = None,0,0
            last = row[2]
            layer = layers[last]
        here = complex(*row[:2])
        if count%2==0:
            e = fit[0] + m.evidence(layer,x,i) @ fit[1:]
            step = None if count==0 else u[i-1]+u[i]
            prior = m.advance(layer,prior,e,here,step)
            z, trust = m.display(layer,prior)
            run = run+1 if count>0 and abs(old-z)<3. else 1
            obs = int(e.argmax())
        else:
            z += u[i]
        old = z
        strength = .70*trust*min(1.,max(0.,(run-2)/4.))
        d = here + strength*m.cap(z-here,22.)
        proposal[i,:2] = d.real,d.imag
        out.append((layer.z, prior, z, strength, obs))
        count += 1
    screen = m.controller.show(b,proposal)
    return out,screen


def replay():
    f = json.loads(job.SEALED.read_text('utf8'))
    job.verify(json.loads(job.RESULT.read_text('utf8')))
    weights = np.asarray(f['fit']['weights'])
    index = job.site.ready()
    coef = job.from_existing()
    atlas = {}
    items = []
    digest = sha256()
    for (s,i,d,h),(_,_,tm,floor) in zip(job.prev.base.frozen(),job.prev.level_screens(),strict=True):
        np.testing.assert_array_equal(d['t'],tm['t'])
        np.testing.assert_array_equal(h['previous'],floor['inertial'])
        if s not in atlas:
            atlas[s] = m.train_map(job.site.training(s,index))
        w = job.site.load(s,job.site.codes(s,'validation')[i],index)
        b = np.c_[h['weak'][:,:2],floor['hybrid'][:,2]]
        out,q = snapshots(m.local.inputs(w,len(b)),b,atlas[s],weights,coef)
        job.prev.old.validate_display(b,q)
        for a in (b,q):
            digest.update(np.rint(np.nan_to_num(a,nan=-1.e7)*1.e6).astype('<i8').tobytes())
            a.setflags(write=False)
        items.append((s,i,d,b,q,out))
    job.require(len(items)==9,'Incomplete attribution')
    return digest.hexdigest(),items


def evaluate(rows):
    classes = {key:Counter() for key in ('far','mid','near')}
    base,adjusted = [],[]
    for s,i,d,b,q,out in rows:
        y = job.study.truth(s,i)
        target = job.xy(y,d['origin'])
        z = target[:,0]+1j*target[:,1]
        ix = d['t'].searchsorted(y[:,0],side='right')-1
        a = job.evaluate(d['t'],b,y,d['origin'])
        r = job.evaluate(d['t'],q,y,d['origin'])
        base.append(a)
        adjusted.append(r)
        for k in np.flatnonzero(a[:,1]==1):
            c = classes['far' if a[k,0]>10. else 'mid' if a[k,0]>5. else 'near']
            c['points'] += 1
            state = out[ix[k+1]]
            if state is None:
                continue
            nodes, p, centre, strength, obs = state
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
    paired = job.study.compare(np.vstack(base),np.vstack(adjusted))
    job.require(paired==json.loads(job.RESULT.read_text('utf8'))['groups']['all']['adaptive'],
                'Replay mismatch')
    return {k:dict(v) for k,v in classes.items()}


def verify(doc):
    job.require(doc['source']==source() and len(doc['signature'])==64,'Changed attribution')
    groups = doc['groups']
    job.require([groups[k]['points'] for k in ('near','mid','far')]==[520,47,26] and
                sum(g['final5'] for g in groups.values())==524,'Coverage mismatch')
    for g in groups.values():
        job.require(g['engaged_wrong10']<=g['engaged']<=g['points'] and
                    g['posterior5']<=g['support5']<=g['points'] and
                    g['mass_under_one_percent']+g['mass_over_half']<=g['points'],'Bounds')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        src = source()
        sig,rows = replay()
        doc = dict(signature=sig,source=src,groups=evaluate(rows))
        verify(doc)
        job.prev.old.save(OUT,doc)
        print(doc['groups'])
