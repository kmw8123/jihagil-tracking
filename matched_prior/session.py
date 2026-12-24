"""Separate training sessions. Rebuild only motion models and magnetic floor maps."""
from collections import Counter
from hashlib import sha256
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn import __version__
from threadpoolctl import threadpool_limits
from survey_mix import survey,banks
from . import fixed as f

check=f.check
sv=f.sv
PACKET=('time','age','db','kind','source')


def version():
    names=('session.py fixed.json ../survey_mix/banks.json ../survey_mix/banks.py '
           '../survey_mix/survey.py ../survey_mix/survey.json ../signal_sequence/prepare.py '
           '../signal_sequence/history.py ../aihub71420/advantage_data.py ../field_timing/proxy.py')
    return f.version()|{k:sha256((f.HERE/k).read_bytes()).hexdigest() for k in names.split()}


def excluded(held):
    check(held in f.YEARS,'Training sites only')
    return [s for s in f.YEARS if s!=held]


def train(held,hashes):
    # Only the motion bank, never the joint arrays.
    parts=[[] for _ in range(3)]
    for s in excluded(held):
        path=sv.OUT/(s+'-fit.npz')
        check(sv.digest(path)==hashes[s],'Changed motion supervision')
        with np.load(path,allow_pickle=False) as data:
            for j,buf in enumerate(parts):
                buf.append(data['motion'+str(j)])
    x,y,w=[np.concatenate(col) for col in parts]
    # Sum and instantaneous radio evidence, packet count and fresh indicator.
    check(x.shape==(len(y),31) and not np.any(x[:,[2,7,11,12]]),'Radio supervision')
    model=HistGradientBoostingRegressor(random_state=714338,max_iter=100,learning_rate=.08,
            max_leaf_nodes=18,min_samples_leaf=55,l2_regularization=2.5,early_stopping=False)
    return {'motion':model.fit(x,y,sample_weight=w/w.mean())},len(y)


def empty(data):
    check(set(data) in ({'t','mag','valid'},{'t','mag','valid','v','f','mark','z'}),
          'Unexpected sensor or label input')
    return data|{k:np.empty(0,int if k in ('kind','source') else float) for k in PACKET}


def load(site,i,signals,folds):
    f.restricted(site,i)
    p=sv.rt.p.path((site,'train',i))
    key=survey.path(site,i)
    check(sv.digest(p)==signals[p.name] and sv.digest(key)==folds[key.name],'Changed fold or archive')
    with np.load(p,allow_pickle=False) as data:
        ref=empty({k:data[k] for k in ('t','mag','valid','v','f','mark','z')})
    with np.load(key,allow_pickle=False) as data:
        fold=int(data['fold'])  # only assignment, no Wi-Fi-derived positional stream
    return ref,fold


def groups(folds):
    check(set(folds)==set(range(4)),'Four session folds required')
    for k in range(4):
        ref=[i for i,a in enumerate(folds) if a!=k]
        test=[i for i,a in enumerate(folds) if a==k]
        check(set(ref).isdisjoint(test) and len(ref)+len(test)==len(folds),'Fold overlap')
        yield ref,test


def forecast(row,h,atlas,model,n):
    x=empty({k:row[k][:n] for k in ('t','mag','valid')})
    v=h['v'][:n]
    s=h['phone_s'][:n]
    scores=sv.infer.rank(x,v,s[:,2],atlas,model,False)
    return f.displays(x['t'],v,s,scores['z'],scores['score'])


def apply(site,recorded,signals,folds,hashes,previous):
    model,nfit=train(site,hashes)
    n=sv.rt.p.N[site]
    ref,labels=zip(*(load(site,i,signals,folds) for i in range(n)))
    rows={}
    counts=Counter(fit=nfit)
    for selected,query in groups(labels):
        atlas=sv.rt.field.build([ref[i] for i in selected])
        check(not any(len(k) for k in atlas[0]) and all(not a.any() for b in atlas[1].values()
              for a in b.radio.values()),'Unexpected survey channels')
        for i in query:
            h=f.get(site,i,recorded)
            row=ref[i]
            for key in ('t','v'):
                np.testing.assert_array_equal(h[key],row[key])
            t=h['t']
            paths,updates=forecast(row,h,atlas,model,len(t))
            if i==query[0]:
                small,_=forecast(row,h,atlas,model,len(t)//2)
                for k,x in small.items():
                    np.testing.assert_array_equal(paths[k][:len(x)],x)
                counts.update(prefix_checks=1)
            w=previous[site,i]
            np.testing.assert_array_equal(w['t'],t)
            out=dict(prior=paths['prior'],phone=h['phone_view'],held=w['base'],
                     session_phone=paths['phone'],session_research=paths['research'])
            check((site,i) not in rows,'Repeated query')
            rows[site,i]=(t,out,w['marks'],w['truth'])
            counts.update(updates)
    return rows,counts


def main():
    src=version()
    start=time.monotonic()
    signals=sv.rt.p.ready()
    recorded=sv.ready()['files']
    hashes=banks.ready()
    folds=survey.ready()
    previous={(s,i):{k:w[k] for k in ('t','base','marks','truth')}
              for s,i,w in f.cache.walks('phone',True)}
    frozen={}
    sizes={}
    for site in f.YEARS:
        rows,stats=apply(site,recorded,signals,folds,hashes,previous)
        frozen.update(rows)
        sizes[site]=stats
        print('Session',site,len(frozen),round(time.monotonic()-start,1),flush=True)
    summary=f.combine(frozen)
    check(src==version() and recorded==sv.ready()['files'] and folds==survey.ready()
          and signals==sv.rt.p.ready() and hashes==banks.ready(),'Inputs changed')
    print(summary['all'],flush=True)
    f.write('session',dict(source=src,sklearn=__version__,counts=sizes,**summary))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
