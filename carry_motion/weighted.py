"""A single post-ablation trial. Supervise high measured speed during training only."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import experiment as e
import numpy as np

def importance(y):
    if y.ndim!=1 or not np.isfinite(y).all() or np.any(y<0) or not len(y):
        raise ValueError('Expected nonnegative finite training distances')
    weight=1+2*np.clip((y-1.)/.5,0.,1.)
    return weight/weight.mean()

def train_weighted(X,y):
    mu=X.mean(0,dtype=np.float64).astype('float32')
    sd=X.std(0,dtype=np.float64).clip(min=1e-4).astype('float32')
    z=np.clip((X-mu)/sd,-6,6)
    net=e.MLPRegressor(hidden_layer_sizes=(48,16),batch_size=128,solver='adam',
        learning_rate_init=.001,alpha=.0001,random_state=e.SEED,
        shuffle=True,early_stopping=False)
    w=importance(y)
    for _ in range(18):net.partial_fit(z,y,sample_weight=w)
    result=dict(type='mlp',mean=mu.tolist(),std=sd.tolist(),
        weights=[[a.tolist(),b.tolist()] for a,b in zip(net.coefs_,net.intercepts_)])
    np.testing.assert_allclose(net.predict(z[:30]).clip(0.,4.),e.predict(X[:30],result),atol=1e-5)
    return result

def summarize(rows,y,p):
    out={'all':e.evaluate(rows,p),'bands':e.bands(y,p)}
    for name,i in [('high',y>=1.5),('remaining',y<1.5)]:
        out[name]=e.errors(y[i],p[i])
    for key in ['fast','hand_fast','pocket_fast','hand_normal','pocket_normal','arm']:
        part=[r for r in rows if e.selected(r[1],r[2],key)]
        out[key]=e.evaluate(part,p[e.mask(rows,key)])
    return out

def main():
    for file,sha in json.loads((e.HERE/'lock.json').read_text()).items():
        if hashlib.sha256((e.HERE/file).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=sha:
            raise ValueError('A baseline file changed')
    train,seen=e.read('train')
    val,other=e.read('val')
    if e.people(train)&e.people(val) or seen&other:raise ValueError('Split overlap')
    if len(e.people(train))!=8 or len(e.people(val))!=2:raise ValueError('Unexpected group count')
    X=np.concatenate([r[3] for r in train])
    y=np.concatenate([r[4] for r in train])
    V=np.concatenate([r[3] for r in val])
    truth=np.concatenate([r[4] for r in val])
    m=json.loads((e.HERE/'full.json').read_text())['members'][0]
    pred=e.predict(V,m)
    base=summarize(val,truth,pred)
    reference=json.loads((e.HERE/'results.json').read_text())
    if e.dataset.rounded(base['all'])!=reference['all']:raise ValueError('Baseline result changed')
    candidate=train_weighted(X,y)
    weighted=summarize(val,truth,e.predict(V,candidate))
    report=dict(train=e.describe(train),validation=e.describe(val),seed=e.SEED,
        train_high_seconds=int(np.sum(y>=1.5)),train_high_weight_fraction=float(importance(y)[y>=1.5].sum()/len(y)),
        baseline=base,weighted=weighted)
    e.save('weighted_model.json',dict(members=[candidate]))
    (e.HERE/'weighted_results.json').write_text(json.dumps(e.dataset.rounded(report),
        indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    files=['lock.json','WEIGHT_PLAN.md','weighted.py','weighted_model.json','weighted_results.json']
    e.save('weighted_lock.json',{f:hashlib.sha256((e.HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in files})
    print('Training high windows',report['train_high_seconds'],report['train_high_weight_fraction'])
    for key in ('all','high','remaining','fast','hand_fast','pocket_fast','hand_normal','pocket_normal','arm'):
        print(key,base[key]['seconds'],[round(float(out[key][k]),5)
           for out in [base,weighted] for k in ('mae_m','bias_m','within_025m')])
    for item in (base,weighted):print('10s',item['all']['block_10s_mae_m'],item['hand_fast']['block_10s_mae_m'])

if __name__=='__main__':
    with e.threadpool_limits(limits=1):main()
