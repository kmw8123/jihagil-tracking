"""Out-of-record local maps, two compact scorers, no development labels or inputs."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from route_transfer import site17 as site
from altitude_transfer.pressure import survey,require
from level_trace import model as trace
from . import model

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE/'weights.json'
BRANCHES = ('no_motion','online')


def stamp(names):
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in names.split()}


def source():
    return stamp('PLAN.md model.py fit.py ../tracking/motion.py ../route_transfer/site17.py '
                 '../level_trace/model.py ../altitude_transfer/pressure.py ../heldout_sources/ipin2017.py '
                 '../signal_sequence/history.py ../tracking/source.py')


def freeze(path,doc):
    if path.exists():
        require(json.loads(path.read_text('utf8'))==doc,'Output differs')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,separators=(',',':'),allow_nan=False)
            f.write('\n')


def sensors(s,part,name):
    require(name in site.codes(s,part),'Development only')
    with np.load(site.release.SITE/part/(name+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in ('PRES','ACCE','GYRO')}


def export(x,target,weight):
    m = GradientBoostingClassifier(n_estimators=64,learning_rate=.08,min_samples_leaf=12,
                                   max_depth=3,random_state=71420,init='zero')
    m.fit(x,target,sample_weight=weight)
    trees = []
    for est in m.estimators_[:,0]:
        g = est.tree_
        trees.append([a.tolist() for a in (g.children_left,g.children_right,g.feature,
                      g.threshold,g.value[:,0,0]*m.learning_rate)])
    params = dict(dimension=x.shape[1],intercept=0.,trees=trees)
    np.testing.assert_allclose(model.predict(x,params),m.predict_proba(x)[:,1],atol=1.e-10,rtol=0.)
    return params


def rows_for(x,levels,t,y):
    ix = t.searchsorted(y[1:,0],side='right')-1
    require(ix.min()>=0 and np.all(y[1:,0]-t[ix]<=.501),'Clock mismatch')
    matches = levels==y[1:,3,None]
    require(np.all(matches.sum(1)==1),'Training class')
    weight = np.where(matches,1.,1./(len(levels)-1))
    weight *= np.where(np.diff(y[:,3])!=0,3.,1.)[:,None]
    return {k:a[ix].reshape(-1,a.shape[-1]) for k,a in x.items()},matches.ravel(),weight.ravel()


def train():
    signature = source()
    manifest = site.ready()
    counts = Counter()
    data = []
    for s in site.SITES:
        rows = site.training(s,manifest)
        counts.update(records=len(rows))
        if len(trace.topology(rows)[0])==1:
            continue
        raw = [sensors(s,'train',name) for name in site.codes(s,'train')]
        for i,w in enumerate(rows):
            net = trace.train(rows[:i]+rows[i+1:])
            profile = survey([(o['mark'],r['PRES']) for j,(o,r) in enumerate(zip(rows,raw,strict=True)) if i!=j])
            require(profile is not None,'Missing fold')
            obs = {k:w[k] for k in trace.FIELDS}
            y = w['mark']
            variants = [raw[i]]
            if len(raw[i]['PRES']):
                variants.append(dict(ACCE=raw[i]['ACCE'],GYRO=np.empty((0,4)),PRES=np.empty((0,2))))
            counts.update(used=1,markers=len(y)-1,changes=int((np.diff(y[:,3])!=0).sum()),
                          masked=int(len(variants)>1),without_pressure=int(not len(raw[i]['PRES'])))
            for r in variants:
                x,_ = model.features(obs,r,w['start'][3],net,profile)
                a,b,c = rows_for(x,profile[0],w['t'],y)
                data.append((a,b,c/len(variants)))
    require(counts['records']==25 and counts['used']==16 and counts['markers']==1110
            and counts['changes']==72,'Changed survey')
    features,labels,mass = zip(*data)
    targets,weight = np.concatenate(labels),np.concatenate(mass)
    np.testing.assert_allclose(weight[targets].sum(),counts['markers']+2*counts['changes'])
    np.testing.assert_allclose(weight[targets].sum(),weight[~targets].sum())
    params = {k:export(np.vstack([r[k] for r in features]),targets,weight) for k in BRANCHES}
    require(signature==source(),'Source drift')
    doc = dict(source=signature,counts=counts,models=params,
               versions=dict(sklearn=sklearn.__version__,numpy=np.__version__))
    freeze(WEIGHTS,doc)
    return counts


def load():
    doc = json.loads(WEIGHTS.read_text('utf8'))
    require(doc['source']==source() and set(doc['models'])==set(BRANCHES),'Stale weights')
    return doc['models']


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        print(train(),flush=True)
