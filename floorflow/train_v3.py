"""Use pressure only on training records, as a vertical motion teacher."""
import sys,os,json
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from floorflow import train,model
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import numpy as np

def fit():
    xx=[];yy=[];yr=[]
    sessions={k:0 for k in train.YEARS}
    for year,_,o in train.data('train'):
        p=o['p']
        if not np.isfinite(p).any():continue
        i=np.arange(12,len(p)-4,2)
        # Approx. 8s window centered at t-2s, with the pressure filter adding latency.
        rise=-8434.5*np.log(p[i+4]/p[i-12])
        take=np.isfinite(rise)&o['valid'][i-1]&(abs(rise)<12.)
        take&=(abs(rise)<.42)|(abs(rise)>=.86)
        if not take.any():continue
        label=np.where(abs(rise[take])<.42,0,np.sign(rise[take])).astype(int)
        xx.append(model.inputs(o)[i[take]-1])
        yy.append(label);yr.extend([year]*len(label))
        sessions[year]+=1
    X=np.vstack(xx)
    Y=np.concatenate(yy)
    yr=np.array(yr)
    summary={}
    for y in train.YEARS:
        summary[y]=dict(zip(['down','flat','up'],[int(((Y==i)&(yr==y)).sum()) for i in (-1,0,1)]))
    print(summary,flush=True)
    scale=StandardScaler().fit(X)
    z=np.clip(scale.transform(X),-5.,5.)
    weight=np.where(yr=='2022',3.,1.)*np.where(Y!=0,3.,1.)
    net=LogisticRegression(C=.02,max_iter=300,random_state=train.SEED).fit(z,Y,sample_weight=weight)
    assert list(net.classes_)==[-1,0,1]
    delta=np.max(abs(softmax(z@net.coef_.T+net.intercept_,axis=1)-net.predict_proba(z)))
    assert delta<1e-9
    data=dict(sessions=sessions,seed=train.SEED,histogram=summary,max_delta=float(delta),
        coef=net.coef_.tolist(),bias=net.intercept_.tolist(),mean=scale.mean_.tolist(),scale=scale.scale_.tolist())
    (HERE/'teacher_v3.json').write_text(json.dumps(data,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    print(sessions,len(Y),delta,net.n_iter_)
if __name__=='__main__':fit()
