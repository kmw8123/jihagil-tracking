"""Anonymous channel-distribution location support for a previously surveyed building."""
from zipfile import ZipFile
import os,json,sys
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
from channel_floor.model import records,SITE,extract,fit,predict,validation_obs
from .cache import record,load_geo,slots,HERE,dump,ROOT,checksum
from .landings import connections
from .protected import protected_path
from .score import groups,collect
from tracking.train import xy

def scans(t,x):
    left=t.searchsorted(t-7.)
    right=np.arange(len(t))+1
    sums=np.vstack((np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)))
    prefix=(sums[right]-sums[left])/(right-left)[:,None]
    return np.c_[x,prefix]

def survey(g):
    xs=[];ys=[]
    for i,((t,x),_,_) in enumerate(records('train')):
        with np.load(SITE/'train'/('train-%03d.npz'%i)) as r:y=r['POSI']
        positions=np.c_[xy(y,g['origin']),y[:,3]]
        k=y[:,0].searchsorted(t)
        k=np.clip(k,1,len(y)-1)
        near=k-((t-y[k-1,0])<(y[k,0]-t))
        mask=np.abs(y[near,0]-t)<=4
        xs.append(scans(t,x)[mask]);ys.append(positions[near[mask]])
    samples=np.vstack(xs)
    keep=samples.any(0)
    landmarks,cls=np.unique(np.vstack(ys),axis=0,return_inverse=True)
    model=ExtraTreesClassifier(n_estimators=192,min_samples_leaf=2,class_weight='balanced',
                               n_jobs=1,random_state=9155)
    model.fit(samples[:,keep],cls.ravel())
    return model,landmarks,keep

def estimates(surveyed,obs):
    model,loc,keep=surveyed
    t,x=obs
    p=model.predict_proba(scans(t,x)[:,keep]) if len(t) else np.empty((0,len(loc)))
    return t,p,loc

# Do not infer altitude from this branch. Anchor only to the current floor.
def adjust(path,t,support,gate,strength,spread):
    times,prob,centers=support
    result=path.copy()
    lag=t.searchsorted(times)
    good=(lag<len(t))&(times>=t[0]-2)
    lag=lag[good]
    if not len(lag):return result
    prior=path[lag]
    d=cdist(prior[:,:2],centers[:,:2])
    p=prob[good]*(prior[:,2,None]==centers[None,:,2])
    p=np.nan_to_num(p/(1+(d/spread)**2))
    group=(cdist(centers[:,:2],centers[:,:2])<5.).astype(float)
    chosen=np.argmax(p@group,axis=1)
    votes=group[chosen]*p
    conf=votes.sum(1)
    target=votes@centers[:,:2]/np.maximum(conf,1.e-9)[:,None]
    residual=target-prior[:,:2]
    offset=np.zeros(2)
    index=0
    for i,row in enumerate(path):
        if i and path[i,2]!=path[i-1,2]:offset[:]=0
        offset*=.96
        while index<len(lag) and lag[index]==i:
            if conf[index]>=gate:
                offset+=strength*(residual[index]-offset)
            index+=1
        result[i,:2]+=offset
    return result

SET={'off':None,'local':(.12,.65,10.),'regional':(.12,.65,25.),
     'high':(.26,.85,25.),'light':(.09,.35,18.)}
def run(part):
    g=load_geo('2022');links=connections('2022')
    classifier=fit()
    loc=survey(g)
    jobs=[j for j in slots(part) if j[0]=='2022']
    if part=='test':
        with ZipFile(os.environ['JIHAGIL_ARCHIVE']) as z:
            names=sorted(n for n in z.namelist() if '(final test)/' in n and n.endswith('.txt'))
            assert len(names)==3
            observations=[extract(z.read(n)) for n in names]
        best=json.loads((HERE/'validation_xy_radio.json').read_text())['best']
        if best=='off':raise ValueError('No eligible candidate')
        methods=['off',best]
    else:
        observations=[validation_obs(j[2]) for j in jobs]
        methods=list(SET)
    rows=[]
    for j,obs in zip(jobs,observations,strict=True):
        x=record(j)
        t=x[2]['t']
        path=protected_path(x,g,links,predict(classifier,obs,t))
        support=estimates(loc,obs)
        tracks={key:(path if key=='off' else adjust(path,t,support,*SET[key])) for key in methods}
        rows.append(list(groups(j,x,tracks)))
    data=collect(rows)
    ref=json.loads((HERE/(part+'_protected.json')).read_text())['results']['2022']
    assert ref==data['off']['all']
    for key,d in data.items():print(part,key,d['all']['pass5'],d['all']['pass3'],d['all']['median_m'],
                                      d['all']['p90_m'],d['no_pressure']['pass5'],d['change']['pass5'])
    if part=='validation':
        eligible=[k for k in methods if data[k]['all']['p90_m']<=ref['p90_m']]
        best=max(eligible,key=lambda k:(data[k]['all']['pass5'],data[k]['all']['pass3']))
    print('selected',best,flush=True)
    result=dict(best=best,scores=data,train_rows=int(loc[0].estimators_[0].tree_.n_node_samples[0]),
                centers=len(loc[1]))
    target=HERE/(part+'_xy_radio.json')
    if target.exists():assert json.loads(target.read_text())==result
    else:dump(target,result)

def lock():
    d=json.loads((HERE/'lock_protected.json').read_text())
    for k,v in d.items():assert checksum(ROOT/k)==v
    for k in ('paired/xy_radio.py','paired/validation_xy_radio.json','paired/XY_RADIO.md'):
        d[k]=checksum(ROOT/k)
    return d

if __name__=='__main__':
    opt=sys.argv[1]
    if opt=='validation':run(opt)
    elif opt=='freeze':
        file=HERE/'lock_xy_radio.json'
        assert not file.exists()
        dump(file,lock())
    elif opt=='test':
        assert json.loads((HERE/'lock_xy_radio.json').read_text())==lock()
        run(opt)
    else:raise ValueError(opt)
