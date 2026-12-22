"""Fit a site-specific residual classifier and select its persistence on train only."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from signal_match.tree import DEPTH, pack
from signal_match.gate import folds, undirected, seq
from vertical_stride.fit import observations as imu
from walking_signal.fit import ROOT, observations, load, motion_file, train_fixes, checksum, verify
from floorflow.v3 import infer as prior
from .model import GRID, KEYS, evidence, predict, admissible, apply

HERE = Path(__file__).resolve().parent
SITE = '2022'


def rows():
    markers = list(train_fixes(SITE))
    groups = folds(markers)
    routes = [undirected(seq(y)) for y in markers]
    assert len(markers) == 89
    for group in range(4):
        assert not ({r for r,k in zip(routes, groups) if k == group} &
                    {r for r,k in zip(routes, groups) if k != group})
    for i,y in enumerate(markers):
        job = (SITE, 'train', i)
        d = load(motion_file(SITE,i))
        o = imu(job,d)
        x,_ = observations(job,d['t'])['combined']
        # Withhold pressure even when available. The provisional floor is computed
        # solely from the start level plus the frozen accelerometer/gyro decoder.
        level = prior({},dict(o,p=[np.nan]),d['start'],dict(levels=[0,1,2]),None)
        inputs, prob, valid = evidence(o,level,x)
        t = d['t']
        a = y[:,0].searchsorted(t).clip(1,len(y)-1)
        a -= (abs(y[a-1,0]-t) < abs(y[a,0]-t)).astype(int)
        delta = y[a,3] - level
        dt = abs(y[a,0]-t)
        keep = (dt <= 1.5) & valid & (t <= y[-1,0]) & (abs(delta) <= 1)
        idx = t.searchsorted(y[1:,0], side='right')-1
        if (idx < 0).any() or (y[1:,0]-t[idx] > .501).any():
            raise ValueError('Marker time')
        yield dict(inputs=inputs, p=prob, valid=valid, keep=keep, label=delta[keep].astype(int),
                   level=level, idx=idx, truth=y[1:,3], change=np.diff(y[:,3])!=0,
                   fold=groups[i], route=routes[i], absent=not np.isfinite(o['p'][0]))


def fit(train,key):
    x = np.vstack([r['inputs'][key][r['keep']] for r in train])
    y = np.concatenate([r['label'] for r in train])
    columns = np.ptp(x,axis=0) > 1.e-7
    clf = ExtraTreesClassifier(n_estimators=96, max_depth=DEPTH, min_samples_leaf=4,
                               random_state=4721, n_jobs=1, class_weight='balanced')
    clf.fit(x[:,columns],y)
    np.testing.assert_array_equal(clf.classes_,[-1,0,1])
    w = dict(pack(clf), columns=columns)
    np.testing.assert_allclose(clf.predict_proba(x[:,columns]),predict(x,w),rtol=0,atol=1.e-10)
    return w


def trials(r, key, w):
    level = r['level']
    prob = predict(r['inputs'][key],w)
    cand = admissible(level,r['p'],r['valid'],prob)
    paths = np.stack([level]+[apply(level,cand,r['valid'],p) for p in GRID])
    wrong = paths[:,r['idx']] != r['truth'][None,:]
    switches = np.count_nonzero(np.diff(paths,axis=1),axis=1)
    return np.stack([wrong.sum(1), (wrong & r['change']).sum(1),
                     (wrong & ~wrong[0]).sum(1), (~wrong & wrong[0]).sum(1), switches],axis=1)


def report(a):
    return [dict(policy=list(policy),wrong=int(err),wrong_change=int(diff),lost=int(lost),
                 recovered=int(fixed),switches=int(count))
            for policy,(err,diff,lost,fixed,count) in zip([(1.,0)]+GRID,a,strict=True)]


def signature():
    return {k:checksum(ROOT/k) for k in ('level_evidence/model.py','level_evidence/fit.py',
            'signal_match/features.py','signal_match/tree.py','signal_match/gate.py',
            'floorflow/v3.py','floorflow/model.py','floorflow/decision_v3.json',
            'floorflow/teacher_v3.json','floors/linear_2022.json','vertical_stride/fit.py')}


def main():
    verify(HERE/'training_lock.json',signature())
    samples = list(rows())
    meta = dict(records=len(samples),routes=len({r['route'] for r in samples}),
                folds=[sum(int(r['fold']==k) for r in samples) for k in range(4)],
                absent=sum(r['absent'] for r in samples), points=sum(len(r['idx']) for r in samples),
                transitions=sum(int(r['change'].sum()) for r in samples),
                frames=sum(len(r['label']) for r in samples))
    print(meta,flush=True)
    for key in KEYS:
        held = []
        for k in range(4):
            w = fit([r for r in samples if r['fold'] != k],key)
            held.extend((trials(r,key,w),r['absent']) for r in samples if r['fold']==k)
        assert len(held)==len(samples)
        full = report(sum(a for a,_ in held))
        absent = report(sum(a for a,b in held if b))
        # Every tracker is graded on identical marks including the reference.
        pick = min(range(len(full)), key=lambda i: (full[i]['wrong'],full[i]['lost'],
                                                    full[i]['switches'],i))
        model = fit(samples,key)
        dest = HERE/(key+'.npz')
        if dest.exists():
            old = load(dest)
            for k in model:np.testing.assert_array_equal(old[k],model[k])
        else:
            np.savez_compressed(dest, **model)
        meta[key] = dict(all=full, absent=absent, selected=pick,
                         sha256=checksum(dest), bytes=dest.stat().st_size)
        print(key,full[0],full[pick],absent[pick],flush=True)
    meta['selected'] = min(KEYS,key=lambda k: tuple(meta[k]['all'][meta[k]['selected']][name]
                                                    for name in ('wrong','lost','switches')))
    verify(HERE/'training.json',meta)


if __name__=='__main__':main()
