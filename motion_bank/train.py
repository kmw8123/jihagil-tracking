"""Learn relative utility per hypothesis from actual training fixes only."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from heading_drift.arbiter import pack,infer
from signal_match.confidence import objective
from .prepare import (HERE,ROOT,YEARS,train_fixes,cache,load,motion_file,geo,xy,
                      MODES,verify,checksum,lock)
from .model import atlas,candidates,NAMES


def examples():
    for yr in YEARS:
        g,_ = geo(yr)
        index = atlas(g)
        for i,y in enumerate(train_fixes(yr)):
            d = load(motion_file(yr,i))
            obs = load(cache(yr,'train',i))
            t = d['t']
            j = t.searchsorted(y[1:,0],side='right')-1
            valid = (j>=0)&(y[1:,0]-t[j]<=.501)&np.isfinite(d['prior'][j]).all(1)
            pos = xy(y[1:][valid],d['origin'])
            true = pos[:,0]+1j*pos[:,1]
            if not len(true):continue
            for k in MODES:
                z,x = candidates(d,obs['pts_'+k],obs[k],index,j[valid])
                errors = abs(z-true[:,None])
                utility = objective(errors)
                yield yr,k,x,utility,errors


def signature():
    return {n:checksum(ROOT/n) for n in ('motion_bank/model.py','motion_bank/train.py',
            'motion_bank/prepare_lock.json','motion_bank/splits.json','heading_drift/arbiter.py',
            'signal_match/confidence.py','signal_match/align.py','heading_drift/stable.py')}


def fit():
    verify(HERE/'prepare_lock.json',lock())
    verify(HERE/'fit_lock.json',signature())
    counts = {yr:{k:dict(sessions=0,markers=0,proposals=0) for k in MODES} for yr in YEARS}
    xx,yy,ww = [],[],[]
    for yr,k,x,u,e in examples():
        c = counts[yr][k]
        c['sessions']+=1
        c['markers']+=len(e)
        useful = np.ptp(e,axis=1)>.001
        c['proposals']+=int(useful.sum())
        if not useful.any():continue
        xx.append(x[useful])
        yy.append((u-u.mean(1,keepdims=True))[useful])
        ww.append(np.full(useful.sum(),1./np.sqrt(len(e))))
    x = np.vstack(xx).reshape(-1,xx[0].shape[-1])
    y = np.vstack(yy).ravel()
    w = np.repeat(np.concatenate(ww),len(NAMES))
    tree = ExtraTreesRegressor(n_estimators=112,max_depth=8,min_samples_leaf=10,
                               random_state=17721,n_jobs=1)
    tree.fit(x,y,sample_weight=w)
    model = pack(tree)
    error = float(np.max(abs(infer(x,model)-tree.predict(x))))
    if error>1.e-10:raise ValueError('Export parity')
    dest = HERE/'rank.npz'
    if dest.exists():
        old = load(dest)
        for k,v in model.items():np.testing.assert_array_equal(old[k],v)
    else:np.savez_compressed(dest,**model)
    verify(HERE/'fit.json',dict(groups=counts,max_export_error=error,
        examples=len(x),width=x.shape[1],weights=checksum(dest)))
    print('Rows and columns',x.shape,'Export difference',error,flush=True)


if __name__=='__main__':
    fit()
