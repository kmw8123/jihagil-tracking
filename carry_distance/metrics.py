"""Within-recording error accounting and finite-population order diagnostic."""
import numpy as np
from . import model


def decompose(record_errors,seconds):
    k=seconds
    values=[]
    systematic=0.
    shuffled=0.
    for err in record_errors:
        n=(len(err)//k)*k
        if n==0:continue
        x=np.asarray(err[:n],float)
        blocks=x.reshape(-1,k).sum(1)
        values.extend(blocks)
        systematic+=len(blocks)*(k*x.mean())**2
        if n>1:
            shuffled+=len(blocks)*k*(n-k)/(n-1)*x.var()
    if not values:return dict(n=0)
    n=len(values)
    errors=np.asarray(values)
    mse=float(np.mean(errors**2))
    return dict(n=n,mae=float(abs(errors).mean()),bias=float(errors.mean()),
        below_zero=int((errors<0).sum()),p90=float(np.quantile(abs(errors),.9)),
        within_5m=int((abs(errors)<=5).sum()),rmse=float(np.sqrt(mse)),
        recording_bias_mse=float(systematic/n),temporal_mse=float(max(0.,mse-systematic/n)),
        shuffled_rmse=float(np.sqrt((systematic+shuffled)/n)))


def report(rows,weights,key):
    masks={'all':np.ones(len(rows),bool)}
    for place in ('hand','pocket'):
        masks[place]=np.array([r[0]==place for r in rows])
        paces=['walking','running'] if key=='ox_transfer' else ['normal','fast']
        for pace in paces:
            mask=np.array([r[:2]==(place,pace) for r in rows])
            if mask.any():masks[place+'_'+pace]=mask
    report={}
    for name in model.NAMES:
        errors=[model.predictions(r[2],weights,name).astype(float)-r[3][None,:] for r in rows]
        for group,mask in masks.items():
            selected=[e for e,use in zip(errors,mask) if use]
            ensemble=[e.mean(0) for e in selected]
            report.setdefault(group,dict(sessions=len(selected)))[name]=dict(
                ensemble={str(k):decompose(ensemble,k) for k in (1,10,30)},
                seed_mae_30=[decompose([e[i] for e in selected],30).get('mae')
                             for i in range(len(weights[name]))])
    return report
