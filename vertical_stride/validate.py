"""Use precomputed online IMU and floor estimates. Score labels only after full prediction."""
import json
import numpy as np
from walking_signal.factor import dest,load,mode,local,asset,predfile,smooth,display,score,package,paired
from walking_signal.fit import observations as signals,causal
from signal_match.align import likelihood
from .fit import HERE,ROOT,source,YEARS,VAL,observations,integrate,chords,verify,checksum,signature,stats
from .model import apply


def predict(job,beta):
    src=load(dest(job))
    d=mode(src,'field')
    d['prior']=np.c_[src['plain'][:,:2],src['prior'][:,2]]
    o=observations(job,d)
    v=apply(o,d['v'],beta)
    c=dict(d,v=v)
    model=asset(job[0],'combined')
    pts=model[1]
    p=load(predfile(job))['combined']
    raw,ok=signals(job,d['t'])['combined']
    _,original=likelihood(model,(causal(raw,d['v'],'combined'),ok))
    np.testing.assert_array_equal(original,p)
    _,new=likelihood(model,(causal(raw,v,'combined'),ok))
    result={}
    for name,m,a in [('prior',d,p),('stride',c,p),('inputs',c,new)]:
        result[name]=smooth(m,display(m,local(m,pts,a),True))
    return result,d,v


def one(job,beta):
    states,d,v=predict(job,beta)
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    j,target,dt,change=chords(d,y)
    old=integrate(d['v'],j)
    corrected=integrate(v,j)
    finite=np.isfinite(target)&(dt>0)
    if not finite.all():raise ValueError('Invalid reference')
    transfer=change!=0
    has=np.full(len(change),bool(d['pressure']))
    masks={'all':np.ones(len(change),bool),'flat':~transfer,'change':transfer,
           'up':change>0,'down':change<0,'change_pressure':transfer&has,
           'change_without_pressure':transfer&~has}
    items={key:(target[x],old[x],corrected[x]) for key,x in masks.items()}
    return score(job,d,states),items


def summarize(rows):
    report=package([r[0] for r in rows])
    report['routes']=paired([r[0] for r in rows])
    ref=json.loads((ROOT/'walking_signal/factor.json').read_text('utf8'))
    for yr in ('all',*YEARS):
        baseline=report['scores'][yr]['prior']
        for name in ('pass5','pass3','p90_m','median_m','floor_count','wrong_xy_only','missing'):
            assert baseline[name]==ref['scores'][yr]['floor_input'][name]
    out={}
    for yr in ('all',*YEARS):
        selected=[q for r,q in rows if yr=='all' or r[0][0]==yr]
        out[yr]={}
        for k in selected[0]:
            truth,a,b=(np.concatenate(t) for t in zip(*(r[k] for r in selected)))
            out[yr][k]=dict(raw=stats(a,truth),corrected=stats(b,truth))
    report['displacements']=out
    return report


def lock():
    return {p:checksum(ROOT/p) for p in ('vertical_stride/training_lock.json',
        'vertical_stride/training.json','vertical_stride/validate.py','walking_signal/factor.json',
        'walking_signal/local.py','walking_signal/screen.py','walking_signal/fit.py')}


def main():
    verify(HERE/'training_lock.json',signature())
    verify(HERE/'validation_lock.json',lock())
    beta=json.loads((HERE/'training.json').read_text('utf8'))['coefficients']
    rows=[]
    for yr in YEARS:
        for i in range(VAL[yr]):
            rows.append(one((yr,'validation',i),beta))
        print(yr,'records',len(rows),flush=True)
    res=summarize(rows)
    verify(HERE/'validation.json',res)
    print('Raw displacement',res['displacements']['all']['change'])
    for n,k in res['scores']['all'].items():
        print(n,k['pass5'],k['pass3'],k['p90_m'],k['changes_joint'],res['motion'][n])


if __name__=='__main__':main()
