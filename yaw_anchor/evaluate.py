"""Open development labels only after all sensor-to-position outputs have been frozen."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.evaluate import truth
from tracking.train import xy
from . import check,read,save,stamp,freeze,pose


def version():
    return freeze.version()|stamp('freeze.json evaluate.py ../route_transfer/evaluate.py')


def error(t,z,levels,y,origin):
    j=t.searchsorted(y[1:,0],side='right')-1
    valid=(j>=0)&(y[1:,0]-t[j]<=.501)&np.isfinite(z[j])&np.isfinite(levels[j])
    target=xy(y[1:],origin)
    distance=np.where(valid,abs(z[j]-target[:,0]-1j*target[:,1]),np.inf)
    same=valid&(levels[j]==y[1:,3])
    return np.c_[distance,same,np.diff(y[:,3])!=0]


def scores(rows):
    value=np.concatenate(rows)
    d=value[:,0]
    ok=value[:,1]==1
    t=value[:,2]==1
    finite=np.isfinite(d)
    m=d[finite]
    return dict(walks=len(rows),points=len(d),floor=int(ok.sum()),missing=int((~finite).sum()),
        pass3=int((ok&(d<=3.)).sum()),pass5=int((ok&(d<=5.)).sum()),horizontal5=int((d<=5.).sum()),
        wrong_xy=int((ok&(d>5.)).sum()),wrong_floor=int((~ok&(d<=5.)).sum()),
        both=int((~ok&(d>5.)).sum()),change=int(t.sum()),change5=int((ok&t&(d<=5.)).sum()),
        median=round(float(np.median(m)),4),p90=round(float(np.quantile(m,.9)),4),
        mean=round(float(m.mean()),4),rmse=round(float(np.sqrt(np.mean(m*m))),4))


def paired(old,new):
    def metric(d):
        x=np.concatenate(d)
        return (x[:,0]<=5.)&(x[:,1]==1)
    a,b=metric(old),metric(new)
    return dict(gained=int((b&~a).sum()),lost=int((a&~b).sum()))


def evaluate(rows):
    streams={}
    indicators={}
    for (s,i),(w,path) in rows.items():
        y=truth(s,i)
        data={'relative':w['begin']+np.cumsum(w['rel'])}
        data.update({k:a for k,a in path.items() if k.split('_')[1] in pose.ARMS})
        keys=['all','absent' if w['natural'] else 'masked',s,
              'multi' if np.any(np.diff(y[:,3])) else 'single']
        for name,z in data.items():
            e=error(w['t'],z,w['f'],y,w['origin'])
            steps=abs(np.diff(np.r_[w['begin'],z]))
            for key in keys:
                streams.setdefault(key,{}).setdefault(name,[]).append(e)
                c=indicators.setdefault(key,{}).setdefault(name,Counter())
                c.update(ticks=len(z),over3mps=int((steps>1.50001).sum()))
                c['max_step']=max(c['max_step'],round(float(steps.max()),4))
    output={}
    for g,d in streams.items():
        output[g]={}
        for k,row in d.items():
            output[g][k]=dict(scores(row),**indicators[g][k],**paired(d['relative'],row))
    pairs={}
    for key,d in streams.items():
        pairs[key]={}
        for mode in pose.CASES:
            pairs[key][mode]={k:paired(d[k],d[mode+'_capped']) for k in
               (mode+'_joint',mode+'_turn',mode+'_rebase','map_capped','gps_capped')}
    return output,pairs


def main():
    src=version()
    data=freeze.all_paths()
    out,pairs=evaluate(data)
    for g in ('absent','masked','all'):
        print(g,[(k,c['pass5'],c['pass3'],c['horizontal5'],c['median']) for k,c in out[g].items()
              if g=='absent' or k.endswith('_capped') or k=='relative'],flush=True)
    check(src==version(),'Inputs changed')
    save('scores',dict(source=src,groups=out,pairs=pairs))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
