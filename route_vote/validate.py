"""Freeze each replay before opening times for scoring or diagnostic counterfactuals."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from walking_signal.view import paired,score,package
from .train import signature,predict,decisions,atlas,geo,NAMES,cache,pool
from .audit import record,jobs,source,clock,display,smooth,local,total
from .prepare import HERE,ROOT,load,OUT,save,verify,checksum


@lru_cache(None)
def load_site(yr):
    return atlas(geo(yr)[0]),load(HERE/'model.npz')


def held(job):
    cache(*job)
    yr,part,i=job
    if part!='validation' or OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Development only')
    return OUT/yr/f'validation-{i:03}.npz'


def tracks(d,values):
    return {k:smooth(d,display(d,pos,True)) for k,pos in values.items()}


def one(job):
    d,pts,p=record(job)
    base=load(cache(*job))
    index,model=load_site(job[0])
    z,x=pool(d,pts,p,base['combined_pts'],base['combined_prob'],index)
    pred=predict(x,model)
    results=decisions(z,pred)
    results['prior']=local(d,pts,p)
    trial=tracks(d,results)
    save(held(job),candidates=z,rank=pred,baseline=results['prior'])
    # Diagnostics start after all estimates have been computed.
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,true=clock(d,y)
    same=d['prior'][i,2]==y[1:,3]
    ref=trial['prior'][i]
    passed=same&(abs(ref[:,0]+1j*ref[:,1]-true)<=5.)
    exact=(abs(z[i]-true[:,None])<=5.)&same[:,None]
    diagnostic=dict(n=len(i),some=int(exact.any(1).sum()),
             any_on_failure=int((~passed&exact.any(1)).sum()),
             candidate={k:int(j) for k,j in zip(NAMES,exact.sum(0))},
             raw={k:int((same&(abs(v[i]-true)<=5.)).sum()) for k,v in results.items()})
    return score(job,d,trial),diagnostic


def lock():
    return {n:checksum(ROOT/n) for n in ('route_vote/validate.py','route_vote/fit.json',
            'route_vote/fit_lock.json','route_vote/model.npz','route_vote/audit.json',
            'walking_signal/factor.json','walking_signal/view.py','walking_signal/validate.py',
            'walking_signal/screen.py','walking_signal/local.py')}


def summarize(rows):
    r=package(rows)
    r['routes']=paired(rows)
    prev=json.loads((ROOT/'walking_signal/factor.json').read_text('utf8'))
    for yr,s in r['scores'].items():
        for k in ('pass5','pass3','floor_count','wrong_both','missing','median_m','p90_m'):
            assert s['prior'][k]==prev['scores'][yr]['floor_input'][k]
    for k,v in r['scores']['all'].items():
        print(k,v['pass5'],v['pass3'],v['p90_m'],r['motion'][k]['ratio'],
               r['motion'][k]['reverse_pct'],v['gain'],v['loss'],flush=True)
    return r


if __name__=='__main__':
    verify(HERE/'fit_lock.json',signature())
    verify(HERE/'validation_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for i,t in enumerate(pool.map(one,jobs())):
            rows.append(t)
            if i%15==0:print('replay',i+1,flush=True)
    result=summarize([r for r,_ in rows])
    result['raw']=total([s for _,s in rows])
    print(result['raw'])
    verify(HERE/'validation.json',result)
