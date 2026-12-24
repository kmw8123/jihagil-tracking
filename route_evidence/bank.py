"""Route-disjoint local reference banks and causal wireless + pressure floor proxies."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from altitude_transfer import pressure
from level_trace import model as height
from signal_match.score import seq,undirected
from route_transfer import infer
from . import HERE,LOCAL,check,stamp,digest,save,read

st=infer.site17
field=infer.field
SITES=st.SITES
SENSOR=('t','v','mag','valid','age','time','db','kind','source','start')


def version():
    return stamp('PLAN.md __init__.py bank.py ../route_transfer/field.py ../route_transfer/infer.py '
        '../route_transfer/site17.py ../route_transfer/training.json ../route_transfer/train.py '
        '../signal_match/score.py ../signal_sequence/early.py ../signal_sequence/history.py '
        '../sequence_match/samples.py ../level_trace/model.py ../altitude_transfer/pressure.py')


def folds(walks):
    groups={}
    for i,w in enumerate(walks):
        key=undirected(seq(w['mark']))
        groups.setdefault(key,[]).append(i)
    universe=set(range(len(walks)))
    seen=set()
    for j,(key,test) in enumerate(groups.items()):
        ref=sorted(universe-set(test))
        check(ref and test and not seen.intersection(test) and
              all(undirected(seq(walks[i]['mark']))!=key for i in ref),'Route leak')
        seen.update(test)
        yield j,ref,test
    check(seen==universe,'Incomplete grouping')


def estimate(obs,p,model,profile):
    check(set(obs)==set(SENSOR),'Signal-only floor input')
    t=obs['t']
    start=obs['start'][3]
    levels=model['levels']
    check(start in levels,'Launch unavailable')
    if len(levels)==1:
        return np.full(len(t),start)
    events=height.scans({k:obs[k] for k in height.FIELDS},model)
    out=height.track(model,events,start,len(t),4,True)
    if len(p) and p[0,0]<=t[0] and profile is not None:
        base=np.zeros((len(t),3))
        base[:,2]=out
        return pressure.correct(t,base,p,start,profile,'early')[:,2]
    return out


def cut(obs,n):
    return infer.truncate(obs,n)|dict(v=obs['v'][:n],start=obs['start'])


def grid(obs,floors,atlas,scorer):
    check(set(obs)==set(SENSOR) and len(obs['v'])==len(floors),'Sensor-only grid')
    q=field.profile(obs,obs['v'],floors,atlas[0],True)
    n=len(q['tick'])
    check(np.array_equal(q['tick'],np.arange(0,len(floors),2)),'1 s ticks')
    z=np.zeros((n,8),complex)
    x=np.zeros((n,8,31),'f4')
    ok=np.zeros((n,8),bool)
    for ids,loc,valid,feats in field.batches(q,atlas[1]):
        a,b=np.nonzero(valid)
        z[ids[a],b]=loc[a,b]
        x[ids[a],b]=feats[a,b]
        ok[ids[a],b]=True
    score=np.zeros_like(ok,'f4')
    if ok.any():
        score[ok]=np.clip(scorer.predict(x[ok]),0.,1.)
    return dict(z=z,ok=ok,x=x,score=score,level=floors,v=obs['v'],t=obs['t'])


def check_cut(part,full,n):
    for key,a in part.items():
        m=n if key in ('level','v','t') else (n+1)//2
        np.testing.assert_allclose(a,full[key][:m],rtol=0.,atol=1.e-6,equal_nan=True)


def name(s,i):
    check(s in SITES and type(i) is int and 0<=i<len(st.codes(s,'train')),'Training only')
    return LOCAL/f'train-{s}-{i}.npz'


def store(f,d):
    if f.exists():
        with np.load(f,allow_pickle=False) as prev:
            check(set(prev)==set(d),'Different payload')
            for k,a in d.items():
                np.testing.assert_array_equal(a,prev[k])
    else:
        with f.open('xb') as fd:
            np.savez_compressed(fd,**d)
    return digest(f)


def main():
    src=version()
    sig=st.ready()
    _,models=infer.train.ready()
    LOCAL.mkdir(parents=True,exist_ok=True)
    check(not LOCAL.is_symlink() and not LOCAL.resolve().is_relative_to(HERE.parent),'Local folder')
    index={}
    sites={}
    for s in SITES:
        rows=st.training(s,sig)
        readings=[]
        for code in st.codes(s,'train'):
            with np.load(st.release.SITE/'train'/(code+'.npz'),allow_pickle=False) as f:
                readings.append(f['PRES'])
        total=Counter()
        for fold,refs,queries in folds(rows):
            train=[rows[i] for i in refs]
            atlas=field.build(train)
            levels=height.train(train)
            profile=pressure.survey([(rows[i]['mark'],readings[i]) for i in refs])
            total.update(folds=1)
            for i in queries:
                obs={k:rows[i][k] for k in SENSOR}
                t=obs['t']
                p=readings[i]
                f=estimate(obs,p,levels,profile)
                d=grid(obs,f,atlas,models['joint'])
                n=len(t)//2
                partial=cut(obs,n)
                early=estimate(partial,p[p[:,0]<=t[n-1]],levels,profile)
                check_cut(grid(partial,early,atlas,models['joint']),d,n)
                path=name(s,i)
                index[path.name]=store(path,d|dict(fold=fold))
                total.update(walks=1,ticks=len(t),candidates=int(d['ok'].sum()),cuts=1,
                             marks=len(rows[i]['mark'])-1)
            print(s,fold,len(refs),len(queries),dict(total),flush=True)
        sites[s]=total
    total=sum(sites.values(),Counter())
    check(total['walks']==len(index)==25 and total['folds']==8 and
          total['marks']==1551 and src==version(),'Expected training only')
    idx=LOCAL/'survey.json'
    if idx.exists():
        check(index==json.loads(idx.read_text('utf8')),'Edited cache')
    else:
        idx.write_text(json.dumps(index,sort_keys=True),'utf8')
    save('bank',dict(source=src,sites=sites,total=total,index=digest(idx)))


def ready():
    d=read('bank')
    file=LOCAL/'survey.json'
    check(d['source']==version() and d['index']==digest(file),'Changed bank')
    return json.loads(file.read_text('utf8'))


def load(s,i,idx):
    f=name(s,i)
    check(digest(f)==idx[f.name],'Bank row')
    with np.load(f,allow_pickle=False) as data:
        return dict(data)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
