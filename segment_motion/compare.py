"""Post-hoc segment scores from completed predictions only."""
from collections import Counter,defaultdict
import numpy as np
from tracking.train import xy
from . import prepare as p,read,save,stamp,check,SITES

e=p.c.e
VIEWS=('prior','recovery','policy','early','grid','ranked')
STAGES=('v','rv')+VIEWS


def version():
    return p.version()|stamp('streams.json compare.py ../tracking/evaluate.py ../tracking/train.py '
                             '../pressure_pair/evaluate.py ../pressure_pair/policy.json ../paired/score.py')


def integrate(step,ends):
    if (step.ndim!=1 or ends.ndim!=1 or not np.issubdtype(ends.dtype,np.integer)
            or not len(ends) or not np.isfinite(step).all() or ends[0]<0
            or ends[-1]>=len(step) or np.any(np.diff(ends)<=0)):
        raise ValueError('Invalid integration window')
    return np.diff(np.r_[0j,np.cumsum(step,dtype=complex)[ends]])


def decompose(actual,estimated):
    if (actual.ndim!=1 or estimated.shape!=actual.shape or not np.isfinite(actual).all()
            or not np.isfinite(estimated).all()):
        raise ValueError('Nonfinite displacement')
    a,b=abs(actual),abs(estimated)
    d=abs(actual-estimated)
    length=abs(a-b)
    angular=np.sqrt(np.maximum(d**2-length**2,0.))
    use=np.minimum(a,b)>=1.
    return np.column_stack((d,b-a,angular,use))


def stats(m):
    d,b,angular,ok=m.T
    usable=ok.astype(bool)
    return dict(n=len(m),error_m=round(float(d.mean()),4),within5=int((d<=5.).sum()),
                bias_m=round(float(b.mean()),4),length_mae_m=round(float(abs(b).mean()),4),
                longer5=int((b>5.).sum()),shorter5=int((b< -5.).sum()),
                short=int((~usable).sum()),angle=int((usable&(angular>abs(b))).sum()),
                length=int((usable&(angular<=abs(b))).sum()))


def analyze(x,y):
    origin=x['origin']
    t=x['t']
    idx=t.searchsorted(y[1:,0],side='right')-1
    true=xy(y,origin)
    loc=true[:,0]+1j*true[:,1]
    actual=np.diff(loc)
    info={k:decompose(actual,integrate(x[k],idx)) for k in ('v','rv')}
    scores={}
    for key in VIEWS:
        values=x[key]
        z=values[idx,0]+1j*values[idx,1]
        info[key]=decompose(actual,np.diff(np.r_[loc[0],z]))
        scores[key]=e.markers(t,values,y,origin)
    m=scores['policy']
    bad=(m[:,0]>5.)&(m[:,1]==1)
    move=m[:,2]==1
    hand=x['hand']
    usable=bool(x['pressure'])
    masks={'all':np.ones(len(actual),bool),'change':move,'same':~move,
           'missing_change':move&~np.full(len(actual),usable),'baro_change':move&usable,
           'policy_xy_change':bad&move,'policy_xy_same':bad&~move,
           'hand_baro':np.full(len(actual),hand and usable),
           'other':np.full(len(actual),not hand)}
    return masks,info,scores


def compare(scores,a,b):
    out=Counter()
    for key,mask in [('five',5.),('three',3.)]:
        left=e.ev.success(scores[a],mask)
        right=e.ev.success(scores[b],mask)
        out[key+'_gain']=int((~left&right).sum())
        out[key+'_loss']=int((left&~right).sum())
    return out


def main():
    src=version()
    index=p.ready()
    rows=defaultdict(list)
    changes=Counter()
    for s in SITES:
        for i in range(p.c.j.g.rec.N[s]):
            x=p.load(s,i,index)
            changes.update(ticks=len(x['v']),walks=1,
                           vector_different=int((abs(x['v']-x['rv'])>.001).sum()))
            masks,info,scores=analyze(x|dict(hand=s in ('2018','2019')),e.ev.truth(s,i))
            for label,ok in masks.items():
                if ok.any():
                    rows[label].append({k:v[ok] for k,v in (info|{'pos_'+k:v for k,v in scores.items()}).items()})
    results={}
    for label,group in rows.items():
        allrows={k:np.vstack([q[k] for q in group]) for k in group[0]}
        scores={k:allrows['pos_'+k] for k in VIEWS}
        positions={k:e.stats(z) for k,z in scores.items()}
        cross={a+'_'+b:compare(scores,a,b) for a,b in [('prior','policy'),('early','ranked'),('policy','ranked')]}
        delta={k:stats(allrows[k]) for k in STAGES}
        results[label]=dict(walks=len(group),positions=positions,delta=delta,pairs=cross)
        print(label,[(k,positions[k]['pass5']) for k in VIEWS],
              [delta[k]['within5'] for k in STAGES],flush=True)
    a=results['all']['positions']
    check(a['policy']==read('../pressure_pair/policy')['groups']['all']['scores']['policy'],'Control changed')
    for label,key in (('grid','baseline'),('ranked','strict')):
        ref=read('../history_rank/metrics')['modes']['research']['scores'][key]
        check(all(a[label][k]==v for k,v in ref.items()),'Previous score changed')
    check(changes['walks']==63 and changes['ticks']==56533 and src==version() and index==p.ready(),'Changed inputs')
    print(changes,flush=True)
    save('comparison',dict(source=src,counts=changes,groups=results))


if __name__=='__main__':
    main()
