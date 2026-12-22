"""Fit two held-route likelihoods for corridor retrieval. Never read development labels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from route_lattice.train import (OUT as BASE,ROOT,load,save,checksum,verify,YEARS,train_fixes,
    motion_file,clock,inertial,apply_guard,load_config,train,model,infer)
from signal_path.survey import file,slots,events,observations,split_indices,aligned
from tracking.train import xy
from .fingerprint import query,series,features,LAGS

HERE=Path(__file__).resolve().parent
OUT=BASE.parent/'passage_match01'
KEYS=('near','dense')


def external(yr,key,task='survey'):
    if (yr not in YEARS or key not in KEYS or task not in ('survey','examples')
        or OUT.resolve().is_relative_to(ROOT.resolve())):raise ValueError('External training only')
    return OUT/yr/f'{task}-{key}.npz'


def expand(d,y,v):
    """Allow interpolated targets only within plausible, same-level training chords."""
    _,loc,near,w,_,_=aligned(d,y)
    t=d['t']
    k=t.searchsorted(y[:,0],side='right')
    s=np.cumsum(np.r_[0j,v])
    a=xy(y,d['origin'])
    pos=a[:,0]+1j*a[:,1]
    dense=near.copy()
    intervals=0
    for j,(lo,hi) in enumerate(zip(k,k[1:])):
        if y[j,3]!=y[j+1,3] or not 20.<y[j+1,0]-y[j,0]<=90.:continue
        if lo>=hi or not np.isfinite(d['prior'][lo:hi]).all() or (d['prior'][lo:hi,2]!=y[j,3]).any():continue
        chord=s[hi]-s[lo]
        true=pos[j+1]-pos[j]
        if min(abs(chord),abs(true))<6. or abs(chord-true)>max(5.,.30*abs(chord)):continue
        ratio=true/chord
        if not .8<=abs(ratio)<=1.25 or abs(np.angle(ratio))>np.pi/10:continue
        i=np.arange(lo,hi)
        i=i[~near[i]]
        if not len(i):continue
        z=pos[j]+(s[i+1]-s[lo])*ratio
        loc[i]=np.c_[z.real,z.imag,np.full(len(i),y[j,3])]
        dense[i]=True
        w[i]=.18
        intervals+=1
    if not np.isfinite(loc[dense]).all():raise ValueError('Bad survey')
    return dict(z=loc[:,0]+1j*loc[:,1],floor=loc[:,2],near=near,dense=dense,w=w),intervals


def row(yr,j,y):
    job=(yr,'train',j)
    d=load(motion_file(yr,j))
    v=apply_guard(inertial(job,d),d['v'],*load_config())
    labels,n=expand(d,y,v)
    t=d['t']
    idx=t.searchsorted(y[1:,0],side='right')-1
    ok=(idx>=0)&(y[1:,0]-t[idx]<=.501)&np.isfinite(d['prior'][idx]).all(1)
    ok&=d['prior'][idx,2]==y[1:,3]
    i,true=clock(d,np.vstack([y[0],y[1:][ok]]))
    x,valid=observations(job,t)['field']
    return dict(**labels,v=v,t=t,field=x[:,:3],mag=valid,pack=load(file(job)),intervals=n,
                prior=d['prior'],i=i,true=true)


def inputs(row,keys):
    return series(row['v'],row['field'],row['mag'],events(row['pack'],row['t'],keys))


def subset(rows,ix,key,keys,raw):
    data=[]
    for j in ix:
        r=rows[j]
        # Keep an observation each second and use the same subsample for both maps.
        g=r[key]&(np.arange(len(r[key]))%2==0)&(r['mag']|raw[j]['r'].any(1))
        data.append({k:v[g] for k,v in dict(**raw[j],**{k:r[k] for k in ('z','floor','w')}).items()})
    return {k:np.concatenate([a[k] for a in data]) for k in data[0]}


def example(row,survey,obs,no_radio):
    x=dict(obs)
    if no_radio:x['r']=np.zeros_like(x['r'])
    level=row['prior'][:,2]
    # For training only query exactly the lags needed for the supervised frames.
    i=row['i']
    chosen=np.unique((i[:,None]-LAGS).clip(0))
    q=query(survey,{k:v[chosen] for k,v in x.items()},level[chosen])
    a={k:np.zeros((len(level),*v.shape[1:]),v.dtype) for k,v in q.items()}
    for k in q:a[k][chosen]=q[k]
    p=row['prior'][:,0]+1j*row['prior'][:,1]
    z,mask,feat=features(a,i,level,row['v'],p)
    keep=mask.any(1)
    return feat[keep],mask[keep],abs(z[keep]-row['true'][keep,None]),np.full(keep.sum(),no_radio)


def one(yr):
    marks=list(train_fixes(yr))
    rows=[row(yr,j,y) for j,y in enumerate(marks)]
    result=dict(walks=len(rows),intervals=sum(int(r['intervals']) for r in rows),
                original=sum(int(r['near'].sum()) for r in rows),
                added=sum(int((r['dense']&~r['near']).sum()) for r in rows))
    examples={key:[] for key in KEYS}
    for s,a,b in [(-1,np.arange(len(rows)),[])]+list(split_indices(marks)):
        keys=slots([rows[j]['pack'] for j in a])[:192]
        raw=[inputs(r,keys) for r in rows]
        for key in KEYS:
            survey=subset(rows,a,key,keys,raw)
            if s==-1:
                save(external(yr,key),keys=keys,**survey)
                result[key]=len(survey['z'])
            for j in b:
                if not len(rows[j]['i']):continue
                for blank in (False,True):
                    examples[key].append(example(rows[j],survey,raw[j],blank))
        del raw
    for key in KEYS:
        x,m,e,off=(np.concatenate(c) for c in zip(*examples[key]))
        if not np.isfinite(x).all() or not np.isfinite(e).all():raise ValueError('Bad training record')
        save(external(yr,key,'examples'),x=x,mask=m,error=e,off=off)
    print(yr,result,flush=True)
    return result


def fit(key):
    rows=[load(external(yr,key,'examples')) for yr in YEARS]
    x,m,e,off=(np.concatenate([a[k] for a in rows]) for k in ('x','mask','error','off'))
    net,curve=train(x,m,e,epochs=20)
    score=infer(x,m,net)
    info={}
    for name,ok in (('full',~off),('none',off)):
        near=(e<=5.)&m
        info[name]=dict(examples=int(ok.sum()),possible=int(near[ok].any(1).sum()),
                        match=int(near[ok,0].sum()),learned_in_sample=int(near[ok,score[ok].argmax(1)].sum()))
    return dict(models=info,loss=curve,hash=model(net,HERE/f'{key}.npz'))


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/PLAN.md','passage_match/fingerprint.py',
         'passage_match/train.py','signal_path/survey.py','survey_align/fit.py',
         'corridor_bank/crossfit.py','corridor_bank/network.py','vertical_stride/guard.json')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        data=dict(zip(YEARS,pool.map(one,YEARS),strict=True))
    stats={k:fit(k) for k in KEYS}
    print([stats[k]['models'] for k in KEYS],flush=True)
    verify(HERE/'training.json',dict(sites=data,training=stats))
