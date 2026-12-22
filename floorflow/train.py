"""Only IPIN training and validation permitted. No archive or scoring reader."""
from pathlib import Path
import os,sys,json
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import numpy as np
from floorflow import model
CACHE=Path(os.environ.get('JIHAGIL_DATA',ROOT.parent/'station-guide/research/tracking-95-cache'))
YEARS=['2019','2020','2022','2025']
SEED=7081

def data(part):
    if part not in ('train','validation'):raise ValueError('Forbidden partition')
    for year in YEARS:
        folder=CACHE/year
        for f in sorted((folder/part).glob('*.npz')):
            with np.load(f,allow_pickle=False) as record:y=record['POSI']
            with np.load(folder/'features'/f.name,allow_pickle=False) as feature:
                o={k:feature[k] for k in ('t','turn','X','valid','p')}
            yield year,y,o

def fitdata():
    xx=[];yy=[];years=[]
    for yr,y,o in data('train'):
        # Weak label at the centre of the historical support, never a model input.
        i=np.searchsorted(y[:,0],o['t']-2.5)
        keep=(i>0)&(i<len(y))&o['valid']
        idx=i[keep]
        targets=np.sign(y[idx,3]-y[idx-1,3]).astype(int)
        x=model.inputs(o)[keep]
        xx.append(x[::2]);yy.append(targets[::2]);years.extend([yr]*len(x[::2]))
    return np.vstack(xx),np.concatenate(yy),np.array(years)

def export(clf):
    if list(clf.classes_)!=[-1,0,1]:raise ValueError('Class order')
    trees=[[],[],[]]
    for batch in clf._predictors:
        for k,tree in enumerate(batch):
            nodes=[]
            for n in tree.nodes:
                nodes.append([-1 if n['is_leaf'] else int(n['feature_idx']),
                    float(n['num_threshold']),int(n['left']),int(n['right']),float(n['value'])])
            trees[k].append(nodes)
    return dict(base=clf._baseline_prediction.ravel().tolist(),trees=trees)

def train():
    from sklearn.ensemble import HistGradientBoostingClassifier
    X,Y,years=fitdata()
    summary={}
    for yr in YEARS:
        summary[yr]=dict(zip(['down','flat','up'],[int(np.sum((Y==i)&(years==yr))) for i in [-1,0,1]]))
    print(summary,flush=True)
    weights=np.where(years=='2022',2.,1.)*np.where(Y==0,1.,1.75)
    net=HistGradientBoostingClassifier(learning_rate=.11,max_iter=50,max_leaf_nodes=10,
        min_samples_leaf=42,l2_regularization=3.,early_stopping=False,random_state=SEED)
    net.fit(X,Y,sample_weight=weights)
    params=export(net)
    delta=float(np.max(abs(net.predict_proba(X[::19])-model.probabilities(X[::19],params))))
    if delta>1e-8:raise ValueError('Numeric prediction mismatch')
    (HERE/'trees.json').write_text(json.dumps(params,separators=(',',':'),allow_nan=False),encoding='utf8')
    (HERE/'training.json').write_text(json.dumps(dict(seed=SEED,targets=summary,
       numeric_max_delta=delta,n=len(Y)),allow_nan=False,indent=2)+'\n',encoding='utf8')
    print('trained',len(Y),delta,flush=True)
if __name__=='__main__':train()
