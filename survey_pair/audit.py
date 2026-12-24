"""Frozen IPIN 2017 development screens. No retraining or decoder label input."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
FILES=('audit.py ../corridor_posterior/inputs.py ../corridor_posterior/inputs.json '
       '../moving_grid/after.py ../moving_grid/recover.py ../moving_grid/after-external.json '
       '../walk_graph/predict.py ../walk_graph/filter.py ../walk_graph/stream-external.json '
       '../walk_graph/evaluate.py ../walk_graph/results-external.json ../route_transfer/evaluate.py '
       '../tracking/evaluate.py ../tracking/train.py ../paired/score.py')


def check(x,message):
    if not x:
        raise ValueError(message)


def source():
    return {name:sha256((HERE/name).read_bytes()).hexdigest() for name in FILES.split()}


def read(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))


def compare_levels(a,b):
    check(a.ndim==b.ndim==1 and a.shape==b.shape and not np.isinf(a).any()
          and not np.isinf(b).any(),'Invalid levels')
    av,bv=np.isfinite(a),np.isfinite(b)
    return Counter(n=len(a),same=int((av&bv&(a==b)).sum()),different=int((av&bv&(a!=b)).sum()),
                   one_missing=int((av^bv).sum()),both_missing=int((~av&~bv).sum()))


def aligned(t,a,b,origin,y,evaluator):
    check(a.shape==b.shape==(len(t),3) and y.ndim==2 and y.shape[1]==4 and
          len(y)>1 and np.isfinite(y).all() and np.isfinite(t).all() and
          np.allclose(np.diff(t),.5,rtol=0,atol=1.e-7) and (np.diff(y[:,0])>0).all(),
          'Invalid alignment')
    ix=t.searchsorted(y[1:,0],side='right')-1
    check(ix.min()>=0 and t[0]>y[0,0],'Launch or timing')
    z=compare_levels(a[ix,2],b[ix,2])
    left=evaluator(t,a,y,origin)
    right=evaluator(t,b,y,origin)
    check(z['different']==z['one_missing']==0 and np.array_equal(left[:,1:],right[:,1:]) and
          np.array_equal(np.isfinite(left[:,0]),np.isfinite(right[:,0])),'Unpaired floor or availability')
    return left,right,z


def tally(a,b,radius):
    check(a.shape==b.shape and a.ndim==2 and a.shape[1]==3 and radius in (3,5) and
          np.array_equal(a[:,1:],b[:,1:]) and np.array_equal(np.isfinite(a),np.isfinite(b))
          and not np.isnan(a).any() and not np.isnan(b).any() and
          (a[:,0]>=0).all() and (b[:,0]>=0).all() and np.isin(a[:,1:],[0,1]).all(),'Inconsistent pair')
    valid=np.isfinite(a[:,0])
    good=a[:,1]==1
    check(not (good&~valid).any(),'Missing counted as correct floor')
    miss=~valid
    wrong=valid&~good
    left=a[:,0]<=radius
    right=b[:,0]<=radius
    count=lambda x:int(np.count_nonzero(x))
    d=dict(n=len(a),floor=count(good),wrong=count(wrong),missing=count(miss))
    for prefix,take in [('hit',good),('wrong',wrong),('xy',valid)]:
        groups=dict(both=left&right,only_base=left&~right,only_graph=~left&right,neither=~left&~right)
        row={k:count(take&v) for k,v in groups.items()}
        row.update(base=count(take&left),graph=count(take&right),either=count(take&(left|right)))
        check(row['either']==row['both']+row['only_base']+row['only_graph']==count(take)-row['neither'],
              'Bad partition')
        d[prefix+'_pair']=row
    for k in ('base','graph','either'):
        check(d['xy_pair'][k]==d['hit_pair'][k]+d['wrong_pair'][k],'Floor gain mismatch')
    return d


def summarize(a,b,gyro,car):
    check(gyro.dtype==car.dtype==np.bool_ and gyro.shape==car.shape==(len(a),),'Bad groups')
    change=a[:,2]==1
    groups=dict(all=np.ones(len(a),bool),gyro=gyro,no_gyro=~gyro,CAR=car,other=~car,
                change=change,stable=~change)
    return {name:{str(radius):tally(a[take],b[take],radius) for radius in (3,5)}
            for name,take in groups.items()}


def load_pair():
    from corridor_posterior import inputs
    from walk_graph import predict
    from moving_grid import after
    manifests=inputs.ready()
    idx=predict.ready('external')
    rows={}
    levels=Counter()
    previous=Counter()
    upstream=Counter()
    for s,i,d in inputs.rows('external',manifests):
        check(s in ('CAR','UJITI','UJIUB') and (s,i) not in rows and
              0<=i<predict.count(s),'Not development')
        q=predict.load('external',s,i,idx)
        np.testing.assert_array_equal(d['t'],q['t'])
        np.testing.assert_allclose(d['origin'],q['origin'],atol=1.e-7,rtol=0)
        np.testing.assert_allclose(d['v'],q['v'],rtol=0,atol=1.e-6)
        left,right=d['base'],q['graph']
        check(left.shape==right.shape==(len(d['t']),3),'Different lengths')
        levels.update(compare_levels(left[:,2],right[:,2]))
        previous.update(compare_levels(left[:,2],q['base'][:,2]))
        upstream.update(compare_levels(left[:,2],d['reference']))
        rows[s,i]=(d['t'],left,right,d['origin'],bool(q['gyro']))
    check(len(rows)==9 and levels['n']==14739 and levels['different']==levels['one_missing']==0 and
          manifests==inputs.ready() and idx==predict.ready('external'),'Unexpected development data')
    check(after.version('external')==read('../moving_grid/after-external.json')['source'],'Stale recovery')
    return rows,dict(screens=levels,pre_graph=previous,reference=upstream)


def grade(rows):
    from route_transfer import evaluate as ev
    all_rows=[]
    levels=Counter()
    groups=set()
    for (s,i),(t,a,b,origin,has) in rows.items():
        y=ev.truth(s,i)
        u,v,z=aligned(t,a,b,origin,y,ev.evaluate)
        order=ev.points(y)
        groups.add((s,min(order,order[::-1])))
        levels.update(z)
        all_rows.append((u,v,np.full(len(u),has),np.full(len(u),s=='CAR')))
    a,b,gyro,car=(np.concatenate(x) for x in zip(*all_rows,strict=True))
    tables=summarize(a,b,gyro,car)
    check((len(a),len(groups),int(car.sum()),int(gyro.sum()),levels['both_missing'])==(607,5,222,369,2),
          'Development denominators')
    for stream,name,key,expected in ((a,'../moving_grid/after-external.json','recovery',349),
                                    (b,'../walk_graph/results-external.json','graph',357)):
        doc=read(name)['values'][key]
        check(ev.tables(stream)==doc['scores'] and doc['scores']['pass5']==expected,'Original scores')
        for subset,label in (('no_gyro','no_gyro'),('CAR','CAR'),('other','unrepeated_walk'),('change','change')):
            x=doc['subsets'][label]
            what='base' if key=='recovery' else 'graph'
            r=tables[subset]
            check((x['n'],x['floor'],x['hit'])==(r['5']['n'],r['5']['floor'],r['5']['hit_pair'][what]),
                  'Original subsets')
    return dict(walks=len(rows),routes=len(groups),marker_levels=levels,groups=tables)


def main():
    sig=source()
    rows,levels=load_pair()
    result=grade(rows)
    check(source()==sig,'Changed sources')
    report=dict(source=sig,tick_levels=levels,**result)
    f=HERE/'aggregate.json'
    if f.exists():
        check(report==read(f.name),'Changed report')
    else:
        with f.open('x',encoding='utf8',newline='\n') as out:
            json.dump(report,out,indent=2,allow_nan=False)
            out.write('\n')
    print(levels,result['marker_levels'])
    for name,table in result['groups'].items():
        r=table['5']
        print(name,r['n'],r['floor'],r['wrong'],r['missing'],r['hit_pair'],r['wrong_pair'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
