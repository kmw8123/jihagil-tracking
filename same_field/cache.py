"""Cross-fit exactly the walking_signal field recipe on training measurements."""
from collections import Counter
from hashlib import sha256
import json,sys,time
import numpy as np
from sklearn import __version__
from threadpoolctl import threadpool_limits
from walking_signal import fit
from signal_match.train import source,target
from signal_match.features import magnetic
from signal_match.gate import folds
from signal_match.score import seq,undirected
from matched_prior import session
from stride_field import records
from causal_audit.isolated import isolated
from corridor_bank.controller import steer,smooth
from . import HERE,LOCAL,SITES,check,digest

p=session.sv.rt.p
SETTINGS=dict(n_estimators=64,max_depth=fit.DEPTH,min_samples_leaf=4,
              random_state=17113,n_jobs=1,class_weight='balanced')


def version():
    keys=('__init__.py cache.py ../walking_signal/fit.py ../signal_match/tree.py '
          '../signal_match/features.py ../signal_match/train.py ../signal_match/extract.py '
          '../signal_match/gate.py ../signal_match/score.py ../stride_field/records.py '
          '../matched_prior/session.py ../survey_mix/survey.py ../survey_mix/survey.json '
          '../signal_sequence/prepare.py ../causal_audit/isolated.py ../motion_bank/model.py '
          '../corridor_bank/controller.py ../walking_signal/screen.py ../tracking/train.py')
    return {k:digest(HERE/k) for k in keys.split()}


def read(year,i,files,groups,manifest,inputs):
    check(year in SITES and type(i) is int and i in range(fit.N[year]),'Training only')
    rec=(year,'train',i)
    w,fold=session.load(year,i,files,groups)
    d=records.get(rec,manifest)
    for a,b in (('t','t'),('active','v')):
        np.testing.assert_array_equal(d[a],w[b])
    with np.load(source(rec),allow_pickle=False) as acc,np.load(target(rec),allow_pickle=False) as mag:
        x,ok=magnetic(d['t'],acc['ACCE'],mag['MAGN'])
    np.testing.assert_array_equal(x[:,:3].astype('f4'),w['mag'])
    np.testing.assert_array_equal(ok,w['valid'])
    for a in (x,ok,d['v'],d['active'],d['prior'],d['t'],w['mark']):
        inputs.update(np.ascontiguousarray(a).tobytes())
    raw={k:d[k] for k in ('t','start','ref','origin','prior','active','v')}
    return dict(raw=raw,field=(x,ok)),w['mark'],fold


def fit_reference(rows,markers,idx):
    train=[]
    for i in idx:
        row=rows[i]
        d=row['raw']
        y,g,w,dt=fit.targets(d,markers[i])
        train.append((y[g],w[g],dt[g],d['v'],g,dict(field=row['field'])))
    x,cells,y,w,_=fit.features(train,'field')
    keep=np.ptp(x,axis=0)>1.e-7
    x=x[:,keep]
    clf=fit.ExtraTreesClassifier(**SETTINGS).fit(x,y,sample_weight=w)
    model=fit.pack(clf)
    audit=x[::max(1,len(x)//128)]
    np.testing.assert_allclose(fit.infer(model,audit),clf.predict_proba(audit),rtol=0.,atol=1.e-10)
    return (cells,model,keep),len(x)


def query(row,model,n):
    cells,tree,keep=model
    d=row['raw']
    x,ok=row['field']
    features=fit.causal(x[:n],d['v'][:n],'field')
    prob=fit.infer(tree,features[:,keep])
    prob[~ok[:n]]=0.
    q=dict(t=d['t'][:n],ref=d['ref'],start=d['start'],prior=d['prior'][:n],v=d['active'][:n])
    goal=isolated(q,cells,prob)
    return smooth(q,steer(q,goal,'adaptive'))


def score(t,prior,base,y,origin):
    j=t.searchsorted(y[1:,0],side='right')-1
    check((j>=0).all() and (np.diff(j)>0).all() and (y[1:,0]-t[j]<=.501).all(),'Clock')
    truth=fit.xy(y[1:],origin)
    total=Counter(walks=1,ticks=len(t),marks=len(j))
    old=None
    for label,z in [('prior',prior),('base',base)]:
        point=z[j]
        valid=np.isfinite(point).all(1)
        level=valid&(point[:,2]==y[1:,3])
        d=np.linalg.norm(point[:,:2]-truth,axis=1)
        hit=(d<=5)&level
        for k,bits in [('floor',level),('pass3',level&(d<=3)),('pass5',hit),('missing',~valid)]:
            total[label+'_'+k]=int(bits.sum())
        if old is None:
            old=hit
        else:
            total.update(gained=int((hit&~old).sum()),lost=int((~hit&old).sum()))
    return total


def publish(path,data):
    if path.exists():
        check(json.loads(path.read_text('utf8'))==data,'Changed '+path.name)
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write('\n')


def site_run(site,mode,folder,index,files,groups,manifest,inputs):
    rows,markers,labels=zip(*(read(site,i,files,groups,manifest,inputs) for i in range(fit.N[site])))
    if mode=='route':
        labels=folds(markers).tolist()
    keys=[undirected(seq(y)) for y in markers]
    seen=set()
    stats=Counter()
    for ref,held in session.groups(labels):
        check(not seen.intersection(held),'Repeated session')
        seen.update(held)
        routes={keys[i] for i in ref}
        if mode=='route':
            check(all(keys[i] not in routes for i in held),'Route overlap')
        model,n=fit_reference(rows,markers,ref)
        stats.update(fits=1,train_samples=n)
        for i in held:
            row=rows[i]
            d=row['raw']
            t=d['t']
            out=query(row,model,len(t))
            np.testing.assert_array_equal(out[:,2],d['prior'][:,2])
            if i==held[0]:
                k=len(t)//2
                np.testing.assert_allclose(out[:k],query(row,model,k),atol=1.e-8,rtol=0.)
                stats.update(cuts=1)
            dest=folder/f'{site}-{i}.npz'
            if dest.exists():
                with np.load(dest,allow_pickle=False) as f:
                    check(set(f.files)=={'t','base'},'Unexpected keys')
                    np.testing.assert_array_equal(f['base'],out)
                    np.testing.assert_array_equal(f['t'],t)
            else:
                with dest.open('xb') as f:
                    np.savez_compressed(f,t=t,base=out)
            index[dest.name]=digest(dest)
            stats.update(score(t,d['prior'],out,markers[i],d['origin']))
            stats.update(repeated=int(keys[i] in routes))
        print(site,stats['walks'],stats['marks'],stats['base_pass5'],flush=True)
    check(len(seen)==len(rows),'Incomplete')
    return stats


def build(mode):
    check(mode in ('session','route'),'Unknown split')
    src=version()
    folder=LOCAL/mode
    folder.mkdir(exist_ok=True,parents=True)
    check(not folder.is_symlink() and not folder.resolve().is_relative_to(HERE.parent),'Private path')
    files=p.ready()
    groups=session.survey.ready()
    manifest=records.manifest()
    inputs=sha256()
    index={}
    sites={s:site_run(s,mode,folder,index,files,groups,manifest,inputs) for s in SITES}
    total=sum(sites.values(),Counter())
    for k in ('prior_missing','base_missing'):
        total.setdefault(k,0)
    check((total['walks'],total['marks'],total['ticks'],total['cuts'])==(311,4032,139021,20)
          and total['prior_pass5']==2976 and total['prior_floor']==total['base_floor']
          and total['base_pass5']==total['prior_pass5']+total['gained']-total['lost']
          and len(index)==311 and src==version(),'Changed outputs')
    dest=folder/'index.json'
    publish(dest,dict(source=src,files=index,inputs=inputs.hexdigest()))
    publish(HERE/(mode+'.json'),dict(source=src,index=digest(dest),settings=SETTINGS,
                   split=mode,sklearn=__version__,sites=sites,total=dict(total)))
    print(mode,dict(total),flush=True)


def walks(mode='session'):
    check(mode in ('session','route'),'Unknown split')
    meta=json.loads((HERE/(mode+'.json')).read_text('utf8'))
    fn=LOCAL/mode/'index.json'
    check(meta['source']==version() and meta['split']==mode and meta['settings']==SETTINGS
          and meta['index']==digest(fn),'Changed cache')
    data=json.loads(fn.read_text('utf8'))
    check(data['source']==meta['source'] and len(data['files'])==311,'Changed index')
    for s in SITES:
        for i in range(fit.N[s]):
            path=fn.parent/f'{s}-{i}.npz'
            check(digest(path)==data['files'][path.name],'Changed walk')
            with np.load(path,allow_pickle=False) as f:
                w=dict(f)
            check(set(w)=={'t','base'} and w['base'].shape==(len(w['t']),3),'Changed keys')
            yield s,i,w


if __name__=='__main__':
    with threadpool_limits(limits=1):
        build(sys.argv[1] if len(sys.argv)>1 else 'session')
