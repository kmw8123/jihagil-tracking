"""Duration guard selected from train-only out-of-group stride predictions."""
import json
import numpy as np
from .fit import (HERE,ROOT,checksum,verify,YEARS,train_fixes,folds,load,
                  motion_file,observations,integrate,chords,fit,stats,signature)
from .model import input_rows,rescale


def options():
    yield (0,0.,0.)
    for k in (2,4,8):
        for threshold in (.2,.5,.8):
            for scale in (.5,1.):
                yield (k,threshold,scale)


def strength(x,cfg):
    k,threshold,scale=cfg
    if k==0:return np.zeros(len(x))
    sign=np.sign(x[:,1]).astype(int)*(x[:,0]>=threshold)
    c=np.cumsum(np.r_[0,sign])
    i=np.arange(1,len(c))
    return (abs(c[i]-c[(i-k).clip(0)])==k)*scale


def apply_guard(o,v,w,cfg):
    x=input_rows(o,v)
    choose=cfg['pressure' if np.isfinite(o['p'][0]) else 'inertial']
    return v+strength(x,choose)*(rescale(v,x,w)-v)


def collect():
    for yr in YEARS:
        refs=list(train_fixes(yr))
        groups=folds(refs)
        for i,y in enumerate(refs):
            d=load(motion_file(yr,i))
            o=observations((yr,'train',i),d)
            pressure='pressure' if np.isfinite(o['p'][0]) else 'inertial'
            v=d['v']
            x=input_rows(o,v)
            j,truth,dt,change=chords(d,y)
            n=integrate(o['valid'].astype(float),j)
            use=(dt>=2)&(dt<=120)&(n>=1.8*dt)&(abs(truth)<=3.8*dt)
            a=integrate(x[:,:4]*v[:,None],j)
            b=integrate(v,j)
            row=(a[use],b[use],truth[use],dt[use],change[use],np.full(int(use.sum()),groups[i]))
            yield pressure,groups[i],row,x[:,:4],v,j,use
        print(yr,'prepared',flush=True)


def predict_training(data):
    allfit=tuple(np.concatenate(x) for x in zip(*(s[2] for s in data)))
    beta=[fit(tuple(z[allfit[-1]!=k] for z in allfit),4) for k in range(4)]
    observed={'pressure':[],'inertial':[]}
    for key,k,row,x,v,j,use in data:
        delta=rescale(v,x,beta[k])-v
        pred=np.column_stack([integrate(v+strength(x,cfg)*delta,j)[use] for cfg in options()])
        observed[key].append((row[2],row[4],pred))
    return observed


def choose(rows):
    truth,change,pred=(np.concatenate(col) for col in zip(*rows))
    s=change==0
    def metrics(v):
        return dict(stable=stats(v[s],truth[s]),transition=stats(v[~s],truth[~s]))
    records=[]
    for config,col in zip(options(),pred.T,strict=True):
        summary=metrics(col)
        if not records:old=summary
        valid=(all(summary['stable'][k]<=old['stable'][k]*1.01 for k in ('vector_mae','chord_mae'))
               and summary['transition']['vector_mae']<=old['transition']['vector_mae'])
        loss=sum(summary['transition'][k] for k in ('vector_mae','chord_mae'))
        records.append(dict(config=list(config),valid=valid,loss=round(loss,4),**summary))
    pick=min((r for r in records if r['valid']),key=lambda r:r['loss'])
    return dict(config=pick['config'],options=records)


def lock():
    return {p:checksum(ROOT/p) for p in ('vertical_stride/guard.py','vertical_stride/CONTINUITY.md',
              'vertical_stride/training_lock.json','vertical_stride/training.json')}


def main():
    verify(HERE/'training_lock.json',signature())
    verify(HERE/'guard_lock.json',lock())
    results={k:choose(s) for k,s in predict_training(list(collect())).items()}
    for key,r in results.items():
        sel=[v for v in r['options'] if v['config']==r['config']][0]
        print(key,r['config'],sel)
    verify(HERE/'guard.json',results)


if __name__=='__main__':main()
