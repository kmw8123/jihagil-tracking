"""Post-hoc isolate the latest scan age and freshness in the segment model.

Fixed variants use the first 11 (IMU), 13 (+magnetic), 14 (+callback freshness),
or 16 (+estimated scan age) columns. Compare endpoint displacement only, after
freezing the nine independent trajectories. Do not use any display or training
anchors to make online corrections.
"""
from hashlib import sha256
import json
import numpy as np
from . import response as r
from altitude_transfer.pressure import require

ARMS = dict(imu=11,mag=13,fresh=14,adaptive=16)
OUTPUT = r.replay.HERE/'ablation.json'


def source():
    return r.source()|r.replay.stamp('coefficients.json response.json ablation.py')


def verify(doc):
    ref = json.loads(r.OUTPUT.read_text('utf8'))
    r.verify(ref)
    params = json.loads(r.WEIGHTS.read_text('utf8'))
    require(doc['source']==source() and doc['prefixes']==9 and len(doc['signature'])==64,'Metadata')
    require(doc['segments']['adaptive']==ref['segments']['adaptive'] and
            doc['coefficients']['adaptive']==params['coefficients']['adaptive'],'Reproduction')
    require(set(doc['segments'])==set(doc['coefficients'])==set(ARMS),'Methods')
    for k,d in ARMS.items():
        values = doc['segments'][k]
        require(np.asarray(doc['coefficients'][k]).shape==(d,2) and values['segments']==568
                and 0<=values['within3']<=values['within5']<=568,'Coverage')


def predict(w,coef):
    require(set(w)==set(r.replay.align.local.FIELDS),'Input')
    features = r.features(w)
    out = {}
    for name,d in ARMS.items():
        a = np.asarray(coef[name])
        q = features[:,:d]@(a[:,0]+1j*a[:,1])
        out[name] = q/np.maximum(1.,abs(q)/1.5)
    return out


def main():
    src = source()
    site = r.replay.old.site
    inputs = r.replay.align.local.inputs
    files,index = r.prepare.ready(),site.ready()
    x,y,a = r.samples(w for yr in r.prepare.YEARS for w in r.prepare.train(yr,files))
    u,v,b = r.samples(w for s in site.SITES for w in site.training(s,index))
    require(a['walks']==311 and b['walks']==25,'Training')
    weight = np.r_[np.ones(len(y)),np.full(len(v),len(y)/len(v))]
    coef = {}
    for k,d in ARMS.items():
        c = r.solve(np.vstack([x,u])[:,:d],np.r_[y,v],weight)
        coef[k] = np.c_[c.real,c.imag].round(12).tolist()
    h = sha256()
    rows = []
    curves = []
    for s in site.SITES:
        for i,(_,w) in enumerate(site.validation(s,index)):
            n = len(w['t'])
            q = predict(inputs(w,n),coef)
            cut = predict(inputs(w,n//2),coef)
            for k,path in q.items():
                np.testing.assert_allclose(path[:n//2],cut[k],rtol=0.,atol=1.e-7)
                h.update(np.rint(np.c_[path.real,path.imag]*1.e6).astype('<i8').tobytes())
                path.setflags(write=False)
            curves.append(q)
            rows.append((s,i,dict(t=w['t'],origin=w['origin']),None))
    frozen = h.hexdigest()
    result = r.segment_grade(rows,curves)
    doc = dict(source=src,prefixes=len(rows),signature=frozen,segments=result,coefficients=coef)
    verify(doc)
    r.replay.old.save(OUTPUT,doc)
    print(result)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
