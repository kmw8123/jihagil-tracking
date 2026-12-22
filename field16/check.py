"""Stratification by surveyed coverage is retrospective and never supplied to inference."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.spatial import cKDTree
from tracking.train import xy
from uah_trial import compare
from outage import evaluate,replay
from . import assessment,stress,stable,prepare,predict,memory,model
from .prepare import sv,HERE,cache

MODES = (*replay.MODES,*stress.PHASES)


def source():
    return {k:sv.train.digest(HERE/k) for k in ['stable.py','stress.py','check.py','memory.json',
                                                '../outage/transition.json']}


def generate(i):
    with threadpool_limits(limits=1):
        a = prepare.load(i)|stress.load(i)
        d = predict.load(i)
        z,p = d['field_z'],d['field_p']
        peaks = memory.clusters(z,p,np.zeros_like(p))
        v = a['velocity']
        anchors = memory.consensus(*peaks,a['none'][:,2],v)
        out = {}
        for mode in MODES:
            original,age = a[mode],a[mode+'_age']
            np.testing.assert_array_equal(original[:,2],a['none'][:,2])
            m = memory.render(original,age,v,*anchors)
            u = stable.render(original,age,v,anchors)
            cut = len(v)//2
            piece = stable.render(original[:cut],age[:cut],v[:cut],tuple(t[:cut] for t in anchors))
            np.testing.assert_array_equal(piece,u[:cut])
            out[mode] = (dict(prior=original,memory=m,stable=u),age)
        return out


def survey_range(labels):
    distances = []
    for omit in set(None if i in cache.REG else i[0] for i in labels):
        group = [i for i in labels if (None if i in cache.REG else i[0])==omit]
        origin = labels[group[0]][3]
        _,bank = model.build(omit,origin)
        index = cKDTree(np.c_[bank.z.real,bank.z.imag,bank.floor*1000.])
        for i in group:
            y = labels[i][4][1:]
            pts = np.c_[xy(y,origin),1000.*y[:,3]]
            distances.append((i,index.query(pts)[0]))
    result = dict(distances)
    return np.concatenate([result[i] for i in labels])


def group_score(group,out):
    labels = assessment.labels(group)
    radius = survey_range(labels)
    masks = dict(near=radius<=5.,far=radius>5.,absent=radius>500.)
    control = sv.train.jsonfile(HERE/'memory.json')[group]
    tables = {}
    for mode in MODES:
        rows = [(row,*out[i][mode]) for i,row in labels.items()]
        report = assessment.checked(group,mode,rows)
        if mode in control and report['scores']['memory']!=control[mode]['scores']['field']:
            raise ValueError('Prior memory score changed')
        data = {k:np.vstack([compare.evaluate(t,p[k],y,origin)
                for (_,_,t,origin,y),p,_ in rows]) for k in report['scores']}
        report['coverage'] = {k:{m:evaluate.delta(data['prior'][mask],data[k][mask])
                                for m,mask in masks.items()} for k in ('memory','stable')}
        tables[mode] = report
    return tables


if __name__=='__main__':
    src = source()
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = dict(zip(prepare.ALL,pool.map(generate,prepare.ALL),strict=True))
    results = {g:group_score(g,out) for g in ('development','regression')}
    if src!=source():
        raise ValueError('Source changed')
    sv.train.dump(HERE/'stability.json',dict(source=src,**results))
