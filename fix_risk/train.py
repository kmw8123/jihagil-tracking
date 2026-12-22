"""Estimate P(next measured location misses by >5 m or level), using training surveys only."""
from collections import Counter
from pathlib import Path
import os
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from aihub71420 import timing, advantage_data as data, transfer_data as wifi
from tracking.train import xy
from radio_shadow.streams import digest, dump, jsonfile
from . import experts, evidence

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('LOCALAPPDATA', Path.home()/'.cache'))/'Jihagil'/'fix-risk01'
FILE = OUT/'gate.joblib'
YEARS = tuple(data.YEARS)
PARAMS = dict(learning_rate=.07, max_iter=90, max_leaf_nodes=11,
              min_samples_leaf=42, l2_regularization=5., random_state=714362,
              early_stopping=False)


def signature():
    names = ('PLAN.md','train.py','experts.py','evidence.py','../aihub71420/advantage_data.py',
             '../aihub71420/transfer_fusion.py','../aihub71420/transfer_data.py',
             '../aihub71420/timing.py','../aihub71420/station_transfer.py',
             '../aihub71420/model.py','../corridor_bank/crossfit.py')
    return {k:digest(HERE/k) for k in names}


def labels(t,level,v,fix,usable,y,origin):
    # Transport a measurement forward only to form the supervision.
    # No label-derived index, time to endpoint, or future motion enters the features.
    ends = t.searchsorted(y[1:,0],side='right')-1
    if (ends<0).any() or (y[1:,0]-t[ends]>.501).any():
        raise ValueError('Training clock')
    actual = xy(y[1:],origin)
    truth = actual[:,0]+1j*actual[:,1]
    times = ends[:,None]-np.arange(11)
    start = np.maximum.accumulate(np.where(np.r_[True,np.diff(level)!=0],np.arange(len(t)),0))
    mask = (times>=start[ends,None]) & usable[times.clip(0)]
    mask &= (y[1:,0,None]-t[times.clip(0)]<=5.+1.e-7)
    i,j = np.nonzero(mask)
    s = times[i,j]
    z = fix[s,1]+1j*fix[s,2]
    u = v.cumsum()
    err = abs(z+u[ends[i]]-u[s]-truth[i])
    bad = (err>5.) | (fix[s,0]!=y[1:,3][i])
    weights = 1./mask.sum(1)[i]
    return s,bad,weights,int(mask.any(1).sum())


def one(year,stations,manifest):
    rows, marks = wifi.gather(year)
    stats = Counter()
    parts = []
    seen = set()
    for _,ref,q in wifi.split_indices(marks):
        if set(ref)&set(q) or seen&set(q) or len(ref)+len(q)!=len(marks):
            raise ValueError('Overlapping walk')
        seen.update(q)
        keys, atlas,_ = wifi.atlas_for(rows,ref)
        for k in q:
            p = data.train_file(year,int(k))
            if timing.hashfile(p)!=manifest[p.name]:
                raise ValueError('Changed training inputs')
            w = data.load(p)
            fix, ex = experts.compute(rows[k][0],w['t'],stations,keys,atlas)
            np.testing.assert_array_equal(fix,w['route'])
            x, use = evidence.build(w['level'],w['active'],w['prior'],w['goal'],fix,ex)
            origin = data.load(data.motion_file(year,int(k)))['origin']
            j,y,weight,n = labels(w['t'],w['level'],w['active'],fix,use,marks[k],origin)
            stats.update(walks=1,markers=len(marks[k])-1,scans=int(ex[:,0].sum()),
                         eligible=int(use.sum()),supervised=n,examples=len(j),failure=int(y.sum()))
            if len(j):
                parts.append((x[j],y,weight))
    if seen!=set(range(len(marks))):
        raise ValueError('Missing training walks')
    print(year,dict(stats),flush=True)
    return combine(parts),stats


def combine(rows):
    return tuple(np.concatenate(a) for a in zip(*rows,strict=True))


def fit(rows):
    x,y,w = combine(rows)
    return HistGradientBoostingClassifier(**PARAMS).fit(x,y,sample_weight=w/w.mean())


def summarize(y,p,w):
    def avg(values):
        return round(float(np.average(values,weights=w)),6)
    mask = p>=evidence.THRESHOLD
    def risk(sel):
        return round(float(np.average(y[sel],weights=w[sel])),6) if sel.any() else None
    return dict(examples=len(y),AUC=round(float(roc_auc_score(y,p,sample_weight=w)),6),
                Brier=avg((p-y)**2),risk=avg(y),withheld=avg(mask),
                risk_kept=risk(~mask),risk_withheld=risk(mask))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if HERE.parent in OUT.resolve().parents:
        raise ValueError('Keep models outside git')
    src = signature()
    info = timing.read('advantage-data')
    stations,models = timing.station_models()
    if models!=info['models'] or info['source']!=timing.hashfile(Path(data.__file__)):
        raise ValueError('Station training configuration changed')
    parts,counts = {},{}
    for year in YEARS:
        parts[year],counts[year] = one(year,stations,info['walks'])
    if sum(x['markers'] for x in counts.values())!=4032 or sum(x['walks'] for x in counts.values())!=311:
        raise ValueError('Incomplete train set')
    reports = {}
    all_rows = []
    for hold in YEARS:
        trained = [v for k,v in parts.items() if k!=hold]
        model = fit(trained)
        x,y,w = parts[hold]
        prediction = model.predict_proba(x)[:,1]
        reports[hold] = summarize(y,prediction,w)
        all_rows.append((y,prediction,w))
    reports['pooled'] = summarize(*combine(all_rows))
    if signature()!=src:
        raise ValueError('Inputs changed during fit')
    model = fit(parts.values())
    joblib.dump(model,FILE,compress=3)
    out = dict(source=src,experts=models,counts=counts,params=PARAMS,columns=model.n_features_in_,
               threshold=evidence.THRESHOLD,crossfit=reports,weights=digest(FILE))
    dump(HERE/'training.json',out)
    print('Building-held-out classifier',reports['pooled'],flush=True)


def ready():
    out = jsonfile(HERE/'training.json')
    if out['source']!=signature() or out['weights']!=digest(FILE):
        raise ValueError('Training changed')
    return out,joblib.load(FILE)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
