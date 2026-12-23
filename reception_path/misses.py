"""How far from the right place was the last map match? Scoring only."""
from collections import Counter
import numpy as np
from route_transfer import online
from . import score as sc,check,MODES,SITES,read,save,stamp


def explain(data,name,y):
    first,_=name.split('_')
    ref=data[first]
    f=ref[:,2]
    z=ref[:,0]+1j*ref[:,1]
    u=data[first+'_v'].cumsum()
    view=data[name]
    q,pos=data[name+'_q'],data[name+'_z']
    m=sc.e.markers(data['t'],view,y,data['origin'])
    idx=data['t'].searchsorted(y[1:,0],side='right')-1
    truth=sc.xy(y[1:],data['origin'])
    run=np.maximum.accumulate(np.where(np.r_[True,np.diff(f)!=0],np.arange(len(f)),0))
    out=Counter()
    for i,(k,a) in enumerate(zip(idx,m,strict=True)):
        if a[1]!=1.:
            out['level']+=1
            continue
        fail=a[0]>5.
        group='miss_' if fail else 'hit_'
        out[group+'n']+=1
        target=complex(*truth[i])
        j=k//2
        if 2*j<run[k]:
            out[group+'new_floor']+=1
            continue
        now=pos[j]+u[k]-u[2*j]
        close=(abs(now-target)<=5.)&(q[j]>0.)
        if not close.any():
            out[group+'outside']+=1
        elif not close[q[j].argmax()]:
            out[group+'other']+=1
        else:
            out[group+'first']+=1
        grid=[]
        for t in range(j,max((run[k]+1)//2-1,j-13),-1):
            grid.append(tuple((p-u[2*t],w) for p,w in zip(pos[t],q[t]) if w>0.))
        fit=online.fit(grid)
        if fit is None:
            out[group+'no_consensus']+=1
            continue
        anchor,quality=fit
        distance=abs(anchor+u[2*j]-z[2*j])
        good=abs(anchor+u[k]-target)<=5.
        accepted=bool(data[name+'_used'][2*j])
        expected=(quality>=.70 and distance<=18. and 2*j!=run[k])
        check(accepted==expected,'Online screen decision')
        category='low' if quality<.70 else 'far' if distance>18. else 'accepted'
        out[group+category+('_good' if good else '_bad')]+=1
    return out


def main():
    src=sc.version()|stamp('scores.json misses.py')
    index=sc.r.ready()
    ref=read('scores')
    counts={}
    for s in SITES:
        for i in range(sc.r.infer.rec.N[s]):
            data=sc.r.load(s,i,index)
            y=sc.e.ev.truth(s,i)
            for a in MODES:
                for b in MODES:
                    name=a+'_'+b
                    counts.setdefault(name,Counter()).update(explain(data,name,y))
    for name,result in counts.items():
        m=ref['scores'][name]
        check(result['hit_n']==m['pass5'] and result['miss_n']==m['wrong_xy_only']
              and result['level']==691-m['floor_count'],'Scoring mismatch')
        check(result['hit_first']+result['miss_first']==ref['proximity'][name]['top1']
              and result['hit_other']+result['miss_other']==ref['proximity'][name]['top8']
                  -ref['proximity'][name]['top1'],'Different query')
        print(name,{k:x for k,x in result.items() if k.startswith('miss_')},flush=True)
    check(index==sc.r.ready() and src==sc.version()|stamp('scores.json misses.py'),'Mismatch')
    save('misses',dict(source=src,groups=counts))


if __name__=='__main__':
    main()
