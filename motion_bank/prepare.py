"""Generate out-of-route likelihoods from training only. No trial labels are copied to disk."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from signal_match.extract import ROOT,YEARS,STORE
from signal_match.train import N,VAL,MODES,observations,train_fixes,catalogue,verify,checksum,xy,geo,DEPTH
from signal_match.gate import folds
from signal_match.score import undirected,seq
from signal_match.motion import motion_file

HERE = Path(__file__).resolve().parent
PRIVATE = STORE.parent/'motion_bank01'


def cache(yr,part,i,kind='signal'):
    if PRIVATE.resolve().is_relative_to(ROOT.resolve()):raise ValueError('External folder required')
    if yr not in YEARS or part not in ('train','validation') or not (0<=i<(N if part=='train' else VAL)[yr]):
        raise ValueError('Only authorized development records')
    if kind not in ('signal','features','rank','modes'):raise ValueError(kind)
    return PRIVATE/yr/f'{part}-{i:03}-{kind}.npz'


def save(p,**d):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        with np.load(p,allow_pickle=False) as f:
            if set(f.files)!=set(d):raise ValueError('Unexpected cache contents')
            for k,v in d.items():np.testing.assert_array_equal(v,f[k])
    else:
        tmp = p.with_suffix('.part')
        with tmp.open('wb') as f:np.savez(f,**d)
        tmp.replace(p)


def load(p):
    with np.load(p,allow_pickle=False) as f:return dict(f)


def one(yr):
    g,_ = geo(yr)
    catalog = catalogue(yr)
    code = {tuple(p):i for i,p in enumerate(catalog)}
    markers = list(train_fixes(yr))
    group = folds(markers)
    routes = [undirected(seq(y)) for y in markers]
    rows = []
    for i,y in enumerate(markers):
        t = load(motion_file(yr,i))['t']
        data = observations((yr,'train',i),t)
        ids = np.array([code[tuple(q)] for q in np.c_[xy(y,g['origin']),y[:,3]]])
        j = y[:,0].searchsorted(t).clip(1,len(y)-1)
        j -= (abs(t-y[j-1,0])<abs(t-y[j,0])).astype(int)
        support = (abs(y[j,0]-t)<=2.) & (t<=y[-1,0])
        rows.append((data,ids[j],support))
    meta = []
    for k in range(4):
        a,b = np.flatnonzero(group!=k),np.flatnonzero(group==k)
        assert not ({routes[j] for j in a}&{routes[j] for j in b})
        outputs = {i:{} for i in b}
        stats = {'held':len(b),'training':len(a)}
        for key in MODES:
            blocks,labels = [],[]
            for i in a:
                data,ids,support=rows[i]
                x,ok=data[key]
                blocks.append(x[support&ok]);labels.append(ids[support&ok])
            x,y = np.vstack(blocks),np.concatenate(labels)
            selected = np.ptp(x,axis=0)>1.e-7
            m = ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=3,
                                     random_state=31187,n_jobs=1,class_weight='balanced')
            m.fit(x[:,selected],y)
            stats[key] = dict(classes=len(m.classes_),windows=len(y))
            for i in b:
                x,ok = rows[i][0][key]
                p = m.predict_proba(x[:,selected])
                p[~ok]=0.
                outputs[i][key] = p
                outputs[i]['pts_'+key] = catalog[m.classes_]
        for i,data in outputs.items():save(cache(yr,'train',int(i)),**data)
        meta.append(stats)
    print(yr,len(rows),len(set(routes)),flush=True)
    return dict(records=len(rows),groups=len(set(routes)),folds=meta)


def lock():
    return {k:checksum(ROOT/k) for k in ('motion_bank/PLAN.md','motion_bank/prepare.py',
             'signal_match/training_lock.json','signal_match/gate_lock.json','signal_match/motion.py',
             'signal_match/features.py','signal_match/followup.json','signal_match/without.json')}


if __name__=='__main__':
    verify(HERE/'prepare_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'splits.json',dict(zip(YEARS,pool.map(one,YEARS),strict=True)))
