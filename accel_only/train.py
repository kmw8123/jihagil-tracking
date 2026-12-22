"""Reproduce the fixed-protocol WUDataset train/development-only experiment."""
import os, sys, json, hashlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from zipfile import ZipFile
from carry import fetch
from accel_only import model
import numpy as np
import sklearn
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

SEED = 37513


def labels(ts, xy, end):
    good = np.isfinite(xy).all(axis=1)
    tm = ts[good]
    if not len(tm):
        raise ValueError('Reference is missing')
    q = end[:, None] + np.array([-1., -.5, 0.])
    j = np.searchsorted(tm, q, side='right') - 1
    if np.any(j < 0) or np.any(q - tm[j] > .0200001):
        raise ValueError('Unreliable reference frame')
    return np.linalg.norm(np.diff(xy[good][j], axis=1), axis=2).sum(axis=1)


def data(part):
    if part not in ('train','val'):
        raise ValueError('Development only')
    records, people, chunks = [], set(), set()
    with ZipFile(fetch.ARCHIVE) as z:
        for i, name in fetch.select(z,part):
            person, place, pace = name.split('/')[1:4]
            if place == 'conbination_scene':
                continue
            people.add(person)
            if place.endswith('_pocket'):
                place = 'pocket'
            a = np.load(fetch.CACHE/'local'/f'{i}.npy', mmap_mode='r', allow_pickle=False)
            acc = np.ascontiguousarray(a[:, :4], dtype=float)
            if not np.all(np.isfinite(acc)):
                raise ValueError('Bad accelerometer')
            for j in range(0,len(a)-799,800):
                chunks.add(hashlib.sha256(acc[j:j+800,1:].astype('<f4').tobytes()).digest())
            end = np.arange(1., np.floor(acc[-1,0]*2.)*.5 + .001, .5)
            y = labels(acc[:,0], a[:,7:9], end)
            records.append((place,pace,acc,end,y))
    return records, people, chunks


def fit(records):
    xx, yy = [], []
    for _, _, acc, t, y in records:
        for idx, m in model._history(acc, t):
            xx.append(model._features(m))
            yy.append(y[idx])
    X, Y = np.vstack(xx), np.concatenate(yy)
    mu = X.mean(axis=0)
    sd = X.std(axis=0).clip(min=1e-4)
    z = np.clip((X-mu)/sd,-6.,6.)
    reg = MLPRegressor(hidden_layer_sizes=(32,12),learning_rate_init=.001,alpha=.0001,
        shuffle=True,early_stopping=False,random_state=SEED,batch_size=128,solver='adam')
    for _ in range(18):
        reg.partial_fit(z,Y)
    layers = list(zip(reg.coefs_,reg.intercepts_))
    def numbers(x):
        return x.round(8).tolist()
    weights = dict(version=model.VERSION,mean=numbers(mu),std=numbers(sd),
                   layers=[[numbers(w),numbers(b)] for w,b in layers])
    (HERE/'weights.json').write_text(json.dumps(weights,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8',newline='\n')
    model.weights.cache_clear()
    p = model._predict(X, np.zeros(len(X),bool), model.weights())
    gap = float(abs(p - reg.predict(z).clip(0.,4.)).max())
    if gap > 1e-4:
        raise ValueError('Numeric export mismatch')
    return dict(windows=len(Y),input_features=X.shape[1],mean_mps=float(Y.mean()),
        parameters=sum(w.size+b.size for w,b in layers),max_export_delta=gap)


def metrics(rows, step):
    y = np.concatenate([r[2][::step] for r in rows])
    p = np.concatenate([r[3][::step] for r in rows])
    v = np.concatenate([r[4][::step] for r in rows])
    e = p-y
    out = dict(recordings=len(rows),windows=len(y),valid=int(v.sum()),
            target_mean_mps=float(y.mean()),predicted_mean_mps=float(p.mean()),
            mae_mps=float(abs(e).mean()),bias_mps=float(e.mean()),
            p90_mps=float(np.percentile(abs(e),90)),within_025_mps=int(((abs(e)<=.25)&v).sum()))
    if step == 2:
        blocks = []
        for _,_,label,pred,_ in rows:
            err = (pred-label)[::2]
            blocks.extend(abs(err[:len(err)//10*10].reshape(-1,10).sum(1)))
        out.update(blocks10=len(blocks),distance10_mae_m=float(np.mean(blocks)))
    return out


def main():
    train, a, x = data('train')
    dev, b, z = data('val')
    if a&b or x&z or [len(a),len(train),len(b),len(dev)] != [8,129,2,42]:
        raise ValueError('Unrecognized or overlapping splits')
    summary = fit(train)
    summary.update(people=len(a),recordings=len(train),total_windows=sum(len(r[-1]) for r in train))
    print(summary,flush=True)
    rows, fixed = [], []
    for place, pace, acc, t, y in dev:
        p,v = model.speed(acc,t)
        rows.append((place,pace,y,p,v))
        fixed.append((place,pace,y,np.full(len(y),summary['mean_mps']),np.ones(len(y),bool)))
    groups = {'all':rows,'training_mean':fixed,'fast':[r for r in rows if r[1]=='fast']}
    for place in ('hand_hold','pocket','waving_arm'):
        groups[place]=[r for r in rows if r[0]==place]
        if place!='waving_arm':
            for pace in ('normal','fast'):
                groups[place+'_'+pace]=[r for r in groups[place] if r[1]==pace]
    report = dict(seed=SEED,numpy=np.__version__,sklearn=sklearn.__version__,train=summary,
        validation_people=len(b),shared_people=len(a&b),shared_aligned_800_sample_blocks=len(x&z),
        validation={k:metrics(r,2) for k,r in groups.items()},every_half_second=metrics(rows,1))
    print(report['validation']['all'],report['every_half_second'],flush=True)
    (HERE/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    files=('model.py','weights.json','train.py','validation.json','PLAN.md','../carry/fetch.py')
    hashes={k:hashlib.sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in files}
    (HERE/'lock.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
