"""Train using only the 25 approved IPIN 2017 training walks."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import sklearn
from altitude_transfer.pressure import require
from level_online import fit as previous
from level_trace import model as trace
from route_transfer import site17 as site
from . import evidence

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE/'weights.json'


def stamp(paths):
    return {p:sha256((HERE/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths.split()}


def source():
    return stamp('fit.py evidence.py PLAN.md ../level_online/model.py ../level_online/fit.py '
                 '../level_trace/model.py ../signal_sequence/history.py ../tracking/motion.py '
                 '../altitude_transfer/pressure.py ../route_transfer/site17.py')


def rows(x,levels,t,y):
    ix = t.searchsorted(y[1:,0],side='right')-1
    match = levels==y[1:,3,None]
    require(ix.min()>=0 and np.all(y[1:,0]-t[ix]<=.501) and np.all(match.sum(1)==1),'Training targets')
    w = np.where(match,1.,1./(len(levels)-1))*np.where(np.diff(y[:,3])!=0,4.,1.)[:,None]
    return x[ix].reshape(-1,x.shape[2]),match.ravel(),w.ravel()


def raw_training(s):
    return [previous.sensors(s,'train',code) for code in site.codes(s,'train')]


def train():
    before = source()
    manifest = site.ready()
    totals = Counter()
    data = []
    for s in site.SITES:
        group = site.training(s,manifest)
        totals.update(walks=len(group))
        levels = trace.topology(group)[0]
        if len(levels)==1:
            continue
        sensors = raw_training(s)
        for i,w in enumerate(group):
            book = evidence.atlas(group[:i]+group[i+1:],sensors[:i]+sensors[i+1:])
            require(np.array_equal(levels,book['profile'][0]),'Fold floor coverage')
            obs,raw = evidence.restrict(w,sensors[i],len(w['t']))
            variants = [raw]
            if len(raw['PRES']):
                variants.append(dict(ACCE=raw['ACCE'],PRES=np.empty((0,2)),GYRO=np.empty((0,4))))
            for r in variants:
                x,_ = evidence.features(obs,r,w['start'][3],book)
                a,b,c = rows(x,levels,w['t'],w['mark'])
                data.append((a,b,c/len(variants)))
            totals.update(folds=1,markers=len(w['mark'])-1,masked=len(variants)-1,
                          change=int((np.diff(w['mark'][:,3])!=0).sum()))
            print('Complete training fold',totals['folds'],flush=True)
    require(totals['walks']==25 and totals['folds']==16 and totals['markers']==1110 and
            totals['change']==72,'Training support')
    xx,labels,mass = zip(*data,strict=True)
    x,y,w = np.vstack(xx),np.concatenate(labels),np.concatenate(mass)
    np.testing.assert_allclose(w[y].sum(),totals['markers']+3*totals['change'])
    np.testing.assert_allclose(w[~y].sum(),w[y].sum())
    params = previous.export(x,y,w)
    require(before==source(),'Source drift')
    doc = dict(source=before,counts=totals,model=params,numpy=np.__version__,sklearn=sklearn.__version__)
    previous.freeze(WEIGHTS,doc)
    print('Training complete',totals,params['dimension'],flush=True)


def load():
    doc = json.loads(WEIGHTS.read_text('utf8'))
    require(doc['source']==source() and doc['counts']['walks']==25 and
            doc['counts']['folds']==16 and doc['counts']['markers']==1110 and doc['counts']['change']==72
            and len(doc['model']['trees'])==64 and doc['model']['dimension']==106,'Trained parameters')
    return doc['model']


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        train()
