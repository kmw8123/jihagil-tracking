"""Paired sensor masking without loading test recordings or radio or trajectory data."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
HISTORY = Path(os.getenv('JIHAGIL_RESEARCH', HERE.parents[1]/'station-guide/research'))
CACHE = Path(os.getenv('JIHAGIL_DATA', HISTORY/'tracking-95-cache'))/'vertical_modes'
MANIFEST = HISTORY/'2026-12-03/vertical-generalization/split-manifest.json'
INPUTS = {
    'train': '4d4b0c43a15af411763decf9f3293921b5b8b4ae2a4c9a0c884f18adaaedac39',
    'validation': '0c28f38db37a1df41d04b45b604cfb5c45dae38841b56f370c248c0fdc25367a',
    'manifest': 'e67174cf0891990408743f46a883b2380545fb6fd8659741c416aa92c96425e7',
}
SEED = 'vertical-generalization-20261203-v1'
COUNTS = {'train': (63, [671,287,292,115,124], 1299), 'validation': (21,[497,160,161,61,64],443)}
OTHER = ('Walking','Running','RampUp','RampDown','Sitting','Standing','LyingDown')
EVENT = ('Upstairs','Downstairs','ElevatorUp','ElevatorDown')
LABELS = ('Other', *EVENT)
ARMS = ('base','twins','augmented','inertial')
METHODS = ('full','masked')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def version():
    names = ('__init__.py','PLAN.md','experiment.py','../vertical_modes/prepare.py')
    return {name: hashlib.sha256((HERE/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for name in names}


def original(part):
    require(part in INPUTS, 'Only training, validation and subject assignments')
    path = MANIFEST if part == 'manifest' else CACHE/(part+'.npz')
    b = path.read_bytes()
    require(hashlib.sha256(b).hexdigest() == INPUTS[part], 'Input digest mismatch')
    return b


def assignment():
    m = json.loads(original('manifest'))
    groups = m['participant_to_split']
    require(m['seed'] == SEED and len(groups) == 106, 'Wrong split')
    names = sorted(groups, key=lambda s: hashlib.sha256((SEED+'|'+s).encode()).hexdigest())
    for part, people in (('train', names[:64]), ('validation', names[64:85])):
        require(set(people) == {s for s,p in groups.items() if p == part}, 'Assignment mismatch')
    return groups


def mask(x):
    require(x.ndim == 2 and x.shape[1] == 36 and np.isfinite(x).all(), 'Invalid input')
    out = x.copy()
    out[:,24:] = 0.
    return out


def rows(part, groups):
    require(part in COUNTS, 'Not a development split')
    people, counts, available = COUNTS[part]
    with np.load(io.BytesIO(original(part)), allow_pickle=False) as f:
        require(set(f.files) == {'x','y','subject','activity'}, 'Unexpected columns')
        x,y,s,t = (f[k] for k in ('x','y','subject','activity'))
    n = sum(counts)
    require(y.shape == s.shape == t.shape == (n,) and x.shape == (n,36)
            and np.isfinite(x).all() and (np.isin(x[:,[0,12,24]], (0,1))).all()
            and len(set(s)) == people and len(set(zip(s,t))) == n
            and all(groups.get(who) == part for who in s), 'Invalid trials')
    activity = np.array([a.split('_')[0] for a in t])
    require(np.isin(activity, OTHER+EVENT).all()
            and np.array_equal(y,[0 if a in OTHER else LABELS.index(a) for a in activity])
            and np.bincount(y).tolist() == counts, 'Wrong label')
    require(np.all(x[x[:,24] == 0,24:] == 0.) and int(x[:,24].sum()) == available,
            'Inconsistent pressure features')
    return x,y,s,activity


def training(arm,x,y):
    require(arm in ARMS and y.shape == (len(x),), 'Invalid training request')
    if arm in ('twins','augmented'):
        return np.vstack((x,x if arm == 'twins' else mask(x))), np.tile(y,2)
    return x if arm == 'base' else x[:,:24], y


def fit(arm,x,y):
    a,b = training(arm,x,y)
    model = RandomForestClassifier(n_estimators=128,random_state=4212,n_jobs=1,bootstrap=True,
                                   min_samples_leaf=1,max_features='sqrt',class_weight='balanced')
    model.fit(a,b)
    require(np.array_equal(model.classes_,np.arange(5)), 'Wrong outputs')
    stamp = hashlib.sha256()
    for estimator in model.estimators_:
        tree = estimator.tree_
        for key in ('feature','threshold','children_left','children_right','value'):
            stamp.update(getattr(tree,key).tobytes())
    return model,dict(rows=len(b),features=a.shape[1],trees=len(model.estimators_),
                      weights_sha256=stamp.hexdigest())


def predict(model,x):
    pred = model.predict(x[:,:model.n_features_in_])
    pred[x[:,0] == 0] = 5
    return pred


def tally(y,p,activity):
    table = np.zeros((5,6),int)
    np.add.at(table,(y,p),1)
    alarm = (p > 0)&(p < 5)
    def counts(a,b):
        return [int((a&b).sum()),int(b.sum())]
    return dict(confusion=table.tolist(), correct=counts(p==y,y>0),
                false_alarm=counts(alarm,y==0),other={k:counts(alarm,activity==k) for k in OTHER})


def delta(a,b,subjects):
    """One cluster per participant. Never inflate the denominator using paired replicas."""
    require(a.dtype == b.dtype == bool and a.shape == b.shape == subjects.shape, 'Unpaired')
    n = len(a)
    ids = np.unique(subjects,return_inverse=True)[1].reshape(-1)
    count = np.bincount(ids)
    gain = int(np.sum(~a&b))
    lost = int(np.sum(a&~b))
    if not n:
        return dict(n=0,gain=0,lost=0,people=0,delta_pp=None,interval_pp=None)
    net = np.bincount(ids,weights=b.astype(int)-a.astype(int))
    k = len(count)
    picks = np.random.default_rng(71462).integers(k,size=(4000,k))
    rate = 100.*net[picks].sum(1)/count[picks].sum(1)
    return dict(n=n,gain=gain,lost=lost,people=k,delta_pp=round(100.*(gain-lost)/n,4),
                interval_pp=np.round(np.percentile(rate,[2.5,97.5]),4).tolist())


def paired(y,a,b,s):
    event = y > 0
    return dict(correct=delta((a==y)[event],(b==y)[event],s[event]),
                false_alarm=delta(((a>0)&(a<5))[~event],((b>0)&(b<5))[~event],s[~event]))


def evaluate(x,y,s,activity,pred):
    require(set(pred) == set(ARMS), 'Missing arm')
    out = {}
    for label,valid in [('all',np.ones(len(y),bool)),('available',x[:,24]==1),('absent',x[:,24]==0)]:
        truth,who,kind = y[valid],s[valid],activity[valid]
        selected = {arm:{m:v[valid] for m,v in block.items()} for arm,block in pred.items()}
        for arm,block in selected.items():
            require(set(block)==set(METHODS), 'Incomplete comparison')
            if arm == 'inertial' or label == 'absent':
                require(np.array_equal(block['full'],block['masked']), 'Unexpected sensitivity')
        result = {arm:{k:tally(truth,v,kind) for k,v in p.items()} for arm,p in selected.items()}
        changes = {arm:paired(truth,p['full'],p['masked'],who) for arm,p in selected.items()}
        comparisons = {a+'_'+b:{m:paired(truth,selected[a][m],selected[b][m],who)
                                 for m in METHODS}
                       for a,b in (('twins','augmented'),('base','augmented'),('inertial','augmented'))}
        out[label] = dict(people=len(set(who)),n=len(who),scores=result,
                          full_to_masked=changes,comparisons=comparisons)
    return out


def experiment():
    source = version()
    groups = assignment()
    x,y,s,_ = rows('train',groups)
    models,parameters = {},{}
    for arm in ARMS:
        models[arm],parameters[arm] = fit(arm,x,y)
    q,t,w,activity = rows('validation',groups)
    require(set(s).isdisjoint(w), 'Group leakage')
    masked = mask(q)
    pred = {arm:dict(full=predict(model,q),masked=predict(model,masked))
            for arm,model in models.items()}
    outcome = evaluate(q,t,w,activity,pred)
    require(version() == source, 'Changed implementation')
    return dict(source=source,inputs=INPUTS,sklearn=sklearn_version,numpy=np.__version__,
                labels=LABELS,models=parameters,groups=outcome)


def main():
    with threadpool_limits(limits=1):
        doc = experiment()
    text = json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    file = HERE/'report.json'
    if file.exists():
        require(json.loads(file.read_text('utf8'))==json.loads(text), 'Different result')
    else:
        with file.open('x',encoding='utf8',newline='\n') as f:
            f.write(text)
    for k,g in doc['groups'].items():
        print(k,g['n'],g['people'])
        for a,v in g['scores'].items():
            print(a,[(m,w['correct'],w['false_alarm']) for m,w in v.items()])
        print(g['comparisons']['twins_augmented'])


if __name__ == '__main__':
    main()
