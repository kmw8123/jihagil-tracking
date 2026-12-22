"""WUDataset development only. Unseen person × carry / pace ablation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'carry'
sys.path.insert(0,str(SRC))
import numpy as np
import sklearn
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
import fetch,motion,dataset

ARMS=('hand','pocket','arm','fast','hand_fast','pocket_fast')
POCKET=('back_pocket','breast_pocket','trouser_pocket')
SEED=32072

def category(tag):
    if tag in POCKET:return 'pocket'
    if tag=='hand_hold':return 'hand'
    if tag=='waving_arm':return 'arm'
    if tag in ('back_bag','hand_bag','shoulder_stick'):return 'other'
    if tag=='conbination_scene':return None
    raise ValueError('Unrecognized placement')

def selected(place,pace,condition):
    if condition=='all':return True
    if condition in ('hand','pocket','arm'):return place==condition
    if condition=='fast':return pace=='fast'
    if condition in ('hand_fast','pocket_fast','hand_normal','pocket_normal'):
        return (place,pace)==tuple(condition.split('_'))
    raise ValueError('Unknown selection')

def read(part):
    if part not in ('train','val'):raise ValueError('Development only')
    rows=[]
    chunks=set()
    with ZipFile(fetch.ARCHIVE) as z:
        for i,n in fetch.select(z,part):
            person,tag,pace=n.split('/')[1:4]
            place=category(tag)
            if place is None:continue
            if pace not in ('slow','normal','fast'):raise ValueError('Unknown pace')
            d=np.load(fetch.CACHE/'local'/f'{i}.npy',allow_pickle=False)
            t=d[:,0]
            sensor=d[:,1:7]
            for j in range(0,len(t)-799,800):
                chunks.add(hashlib.sha256(sensor[j:j+800].astype('<f4').tobytes()).digest())
            ends=np.arange(1.,np.floor(t[-1])+.01)
            binned,imu_ok=motion.bins(t,sensor,ends)
            y,ref_ok,_=dataset.targets(t,d[:,7:9],ends)
            if not (imu_ok.all() and ref_ok.all() and np.isfinite(y).all()):
                raise ValueError('Unavailable sensor or label')
            x=motion.features(motion.signals(binned))
            if not np.isfinite(x).all():raise ValueError('Missing feature')
            rows.append((person,place,pace,x,y))
    return rows,chunks

def people(rows):return {r[0] for r in rows}

def mask(rows,condition):
    return np.concatenate([np.full(len(y),selected(p,s,condition),bool) for _,p,s,_,y in rows])

def describe(rows):
    return dict(people=len(people(rows)),sessions=len(rows),seconds=sum(len(r[-1]) for r in rows))

def fit(X,y):
    mu=X.mean(0,dtype=np.float64).astype('float32')
    sd=X.std(0,dtype=np.float64).clip(min=1e-4).astype('float32')
    z=np.clip((X-mu)/sd,-6,6)
    net=MLPRegressor(hidden_layer_sizes=(48,16),batch_size=128,solver='adam',
                     learning_rate_init=.001,alpha=.0001,random_state=SEED,
                     shuffle=True,early_stopping=False)
    for _ in range(18):net.partial_fit(z,y)
    params=list(zip(net.coefs_,net.intercepts_))
    result=dict(type='mlp',mean=mu.tolist(),std=sd.tolist(),
                weights=[[a.tolist(),b.tolist()] for a,b in params])
    np.testing.assert_allclose(net.predict(z[:30]).clip(0.,4.),predict(X[:30],result),atol=1e-5)
    return result

def predict(X,m):
    arr=lambda x:np.asarray(x,dtype=np.float32)
    z=np.clip((X-arr(m['mean']))/arr(m['std']),-6,6)
    return motion.run_mlp(z,[(arr(a),arr(b)) for a,b in m['weights']]).clip(0.,4.)

def errors(y,p):
    if not len(y):return {'seconds':0}
    e=p-y
    return dict(seconds=len(y),true_mean_m=y.mean(),estimated_mean_m=p.mean(),
        mae_m=np.mean(abs(e)),bias_m=e.mean(),p90_m=np.percentile(abs(e),90),
        within_025m=np.mean(abs(e)<=.25))

def evaluate(rows,p):
    y=np.concatenate([r[-1] for r in rows])
    if not len(y)==len(p):raise ValueError('Length mismatch')
    out=errors(y,p)
    i=0
    episodes=[]
    windows=[]
    for *_,truth in rows:
        delta=p[i:i+len(truth)]-truth
        i+=len(truth)
        episodes.append(abs(delta).mean())
        windows.extend(abs(delta[:(len(delta)//10)*10].reshape(-1,10).sum(1)))
    out.update(mae_session_m=float(np.mean(episodes)),blocks_10s=len(windows),
               block_10s_mae_m=float(np.mean(windows)) if windows else None)
    return out

def bands(y,p):
    ranges=[('under_05',0,.5),('05_to_1',.5,1.),('1_to_15',1.,1.5),('15_or_more',1.5,np.inf)]
    result={}
    for name,lo,hi in ranges:
        k=(y>=lo)&(y<hi)
        result[name]=errors(y[k],p[k])
    return result

def save(filename,x):
    (HERE/filename).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,
        indent=2 if filename=='results.json' else None)+'\n',encoding='utf8',newline='\n')

def experiment():
    train,seen=read('train')
    val,other=read('val')
    if people(train)&people(val) or seen&other:raise ValueError('Split overlap')
    if len(people(train))!=8 or len(people(val))!=2:raise ValueError('Unexpected group count')
    X=np.concatenate([r[3] for r in train])
    y=np.concatenate([r[4] for r in train])
    V=np.concatenate([r[3] for r in val])
    truth=np.concatenate([r[4] for r in val])
    summary=dict(train=describe(train),validation=describe(val),seed=SEED,
        numpy=np.__version__,sklearn=sklearn.__version__,features=X.shape[1],
        shared_people=0,shared_aligned_imu_blocks_800=0)
    print(summary,flush=True)
    model=fit(X,y)
    p=predict(V,model)
    summary['all']=evaluate(val,p)
    summary['train_mean_baseline']=evaluate(val,np.full(len(truth),y.mean()))
    summary['speed_bins']={'all':bands(truth,p)}
    summary['ablation']={}
    order=np.random.default_rng(SEED-1).permutation(len(y))
    for key in ARMS:
        exclude=mask(train,key)
        keep=~exclude
        matched=order[:int(keep.sum())]
        if not exclude[matched].any():raise ValueError('Control missing condition')
        keep_rows=[r for r in train if not selected(r[1],r[2],key)]
        if len(people(keep_rows))!=8:raise ValueError('Training group mismatch')
        rows=[r for r in val if selected(r[1],r[2],key)]
        idx=mask(val,key)
        u=predict(V,fit(X[keep],y[keep]))
        q=predict(V,fit(X[matched],y[matched]))
        stats=dict(train_after_exclusion=describe(keep_rows),validation=describe(rows),
            matched_windows=len(matched),matched_condition_windows=int(exclude[matched].sum()),
            all=evaluate(rows,p[idx]),matched=evaluate(rows,q[idx]),excluded=evaluate(rows,u[idx]))
        if key=='fast':
            summary['speed_bins']['no_fast_training']=bands(truth,u)
        if key in ('hand','pocket','fast'):
            stats['conditions']={}
            for sub in ('hand_normal','hand_fast','pocket_normal','pocket_fast'):
                selected_rows=[r for r in rows if selected(r[1],r[2],sub)]
                if not selected_rows:continue
                j=idx&mask(val,sub)
                stats['conditions'][sub]=dict(validation=describe(selected_rows),
                    all=evaluate(selected_rows,p[j]),matched=evaluate(selected_rows,q[j]),
                    excluded=evaluate(selected_rows,u[j]))
        summary['ablation'][key]=stats
        print(key,stats['validation'],[round(float(stats[m]['mae_m']),4) for m in
              ('all','matched','excluded')],flush=True)
    save('full.json',dict(members=[model]))
    save('results.json',dataset.rounded(summary))
    files=['PLAN.md','experiment.py','full.json','results.json',
           '../carry/fetch.py','../carry/motion.py','../carry/dataset.py']
    save('lock.json',{f:hashlib.sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in files})

if __name__=='__main__':
    with threadpool_limits(limits=1):experiment()
