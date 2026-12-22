"""Train/dev only: phone IMU walking-vs-running, including cross-placement transfer."""
from pathlib import Path
import sys,os,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from activity import experiment as source
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
import numpy as np

def get(part):
    if part not in ('train','validation'):raise ValueError('Development only')
    X,Y,subject,carry,valid,_=source.dataset(part)
    k=Y>0
    return X[k],Y[k]-1,subject[k],carry[k],valid[k]

def measure(y,p):
    cm=np.array([[np.sum((y==a)&(p==b)) for b in (0,1,-1)] for a in (0,1)])
    return dict(windows=len(y),matrix=cm.tolist(),correct=int((y==p).sum()),
        accuracy=float((y==p).mean()),balanced_accuracy=float((np.diag(cm)/cm.sum(1)).mean()))

def main():
    X,Y,people,where,valid=get('train')
    V,Z,who,place,ok=get('validation')
    if set(people)&set(who):raise ValueError('Development split overlap')
    out={}
    for source_name in ('both',*source.CARRY):
        k=valid.copy()
        if source_name!='both':k&=where==source_name
        model=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=3,max_features='sqrt',
            class_weight='balanced',random_state=source.SEED,n_jobs=1).fit(X[k],Y[k])
        pred=np.where(ok,model.predict(V),-1)
        val={}
        for key in ('both',*source.CARRY):
            keep=np.ones(len(Z),bool) if key=='both' else place==key
            val[key]=dict(people=len(set(who[keep])),**measure(Z[keep],pred[keep]))
        out[source_name]=dict(train_windows=int(k.sum()),train_people=len(set(people[k])),validation=val)
    (HERE/'modes.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    print(out)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
