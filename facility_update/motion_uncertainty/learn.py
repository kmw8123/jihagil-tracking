"""Error growth from training buildings only."""
from hashlib import sha256
from sklearn.ensemble import ExtraTreesRegressor
import sklearn
from ..motion_fix.train import model,src,xy,course,np

def memory(v,n):
    table=np.cumsum(np.r_[0.,v])
    i=np.arange(1,len(v)+1)
    return table[i]-table[np.maximum(0,i-n)]

def features(step):
    r=np.abs(step)
    prev=np.r_[0j,step[:-1]]
    cos=(step*prev.conjugate()).real/np.maximum(1e-8,r*np.abs(prev))
    turn=np.where((r>=.05)&(np.abs(prev)>=.05),np.arccos(np.clip(cos,-1.,1.)),0.)
    columns=[]
    for n in (4,16):
        d=memory(r,n)
        size=np.minimum(n,np.arange(1,len(r)+1))
        columns.extend([np.abs(memory(step,n))/np.maximum(d,.01),
            d/size, memory(turn,n)/size, np.sqrt(np.maximum(0.,memory(r*r,n)/size-(d/size)**2)),
            memory(r<.05,n)/size])
    return np.column_stack(columns)

def pairs(w,raw,y):
    z=xy(y,y[0,1:3])
    target=z[:,0]+1j*z[:,1]
    steps=course(raw)
    j=w['t'].searchsorted(y[:,0],side='right')
    change=lambda arr:np.diff(np.cumsum(np.r_[0.,arr])[j])
    path=change(abs(steps))
    dt=np.diff(y[:,0])
    ok=(change(~np.isfinite(raw).all(1))==0)&(np.diff(y[:,3])==0)&(dt>=2)&(dt<=40)&(path>=2)
    err=abs(change(steps)-np.diff(target))
    rate=err[ok]/path[ok]
    return j[1:][ok]-1,rate

def fit(config):
    x=[];y=[];weights=[]
    counts={}
    data={s:[] for s in src.TRAIN}
    for site,f in src.files(src.TRAIN):
        w=src.view(site,f)
        raw=model.predict(w,*config)
        i,ratio=pairs(w,raw,src.label(f))
        data[site].append((features(course(raw))[i],np.log(np.clip(ratio,.02,1.5))))
    for site,ls in data.items():
        a,b=map(np.concatenate,zip(*ls))
        src.check(len(ls)==src.TRAIN[site] and len(a)==len(b)>30,'Missing building')
        counts[site]=dict(walks=len(ls),segments=len(a),contributing=sum(int(len(v)>0) for v,r in ls))
        x.append(a);y.append(b);weights.append(np.ones(len(b))/len(b))
    x,y,wt=map(np.concatenate,(x,y,weights))
    reg=ExtraTreesRegressor(n_estimators=96,max_depth=6,min_samples_leaf=16,
                            n_jobs=1,random_state=904719)
    reg.fit(x,y,sample_weight=wt)
    centre=float(np.average(reg.predict(x),weights=wt))
    h=sha256()
    for t in reg.estimators_:
        for attr in ('feature','threshold','children_left','children_right','value'):
            h.update(getattr(t.tree_,attr).tobytes())
    info=dict(segments=counts,centre=centre,sklearn=sklearn.__version__,columns=x.shape[1],trees=h.hexdigest())
    return (reg,centre),info

def multiplier(steps,fit):
    reg,centre=fit
    logerr=(reg.predict(features(steps))-centre)*.5
    length=np.abs(steps)
    v=np.clip(np.exp(logerr),.5,2.)
    sm=memory(v*length,16)/np.maximum(memory(length,16),1.e-6)
    return np.where(length<.05,1.,np.clip(sm,.5,2.))

def proposal(start,context,fitted):
    from ..anchor_guard.stream import Pair
    branch=Pair(start,True)
    vec=np.asarray([r[1] for r in context])
    scale=multiplier(vec,fitted)
    history=[];out=[]
    for c,k in zip(context,scale,strict=True):
        corrected=(*c[:4],c[4]*float(k),*c[5:])
        value,taken,blocked=branch.advance(corrected)
        out.append(value)
        history.append((taken,blocked,float(k)))
    return np.array(out),history,[]
