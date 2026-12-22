"""Compare AI Hub transfer and its controls at all existing IPIN development markers."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from passage_match import selection as pm
from signal_match.score import undirected,seq
from .transfer_data import observe
from .transfer_fusion import proposals,apply,NAMES
from .transfer_train import hashfile
from .importer import ROOT

HERE=Path(__file__).resolve().parent
REF=json.loads((pm.HERE/'selection.json').read_text('utf8'))
SOURCES=['transfer_data.py','transfer_train.py','transfer_fusion.py','transfer_eval.py','model.py']


def predict_walk(job,mode):
    d=pm.load(pm.cache(job,mode))
    q=pm.load(pm.output(job,mode))
    baseline=pm.load(pm.final_file(job,mode))
    screen=baseline['screen']
    target=baseline['target']
    def view(goal):
        x=pm.display(d,q,goal,policy='momentum')
        return pm.corrected(job,d,x) if mode=='full' else x
    np.testing.assert_allclose(view(target),screen,atol=1.e-6,rtol=0.)
    observed=observe(job,mode,d['start'][0])
    votes,n=proposals(job[0],observed,d['t'])
    if mode=='none' and n:
        raise ValueError('Radio appeared after masking')
    if mode=='sparse' and (np.diff(observed.t)<30.-1.e-7).any():
        raise ValueError('Frequency cap')
    views={'baseline':screen}
    counts=Counter(walks=1,ticks=len(target),scans=n)
    for name in NAMES:
        goal=apply(d['prior'],d['active'],target,d['take'],votes[name])
        changed=abs(goal-target)>1.e-7
        counts[name+'_ticks']=int(changed.sum())
        counts[name+'_fixes']=int(np.isfinite(votes[name][:,0]).sum())
        if mode=='none':
            np.testing.assert_array_equal(target,goal)
        views[name]=view(goal) if changed.any() else screen.copy()
        v=views[name]
        jumps=np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1)
        if (jumps>1.50001).any():
            raise ValueError('Display speed cap exceeded')
        counts[name+'_floor_differences']=int(np.count_nonzero(~np.isclose(
            v[:,2],screen[:,2],equal_nan=True)))
    return d,views,counts


def score_walk(job,d,views):
    with np.load(pm.source(job),allow_pickle=False) as f:
        y=f['POSI']
    idx,loc=pm.clock(d,y)
    truth=y[1:,3]
    transition=truth!=y[:-1,3]
    route=job[0],undirected(seq(y))
    table={}
    for name,view in views.items():
        x=view[idx]
        level=x[:,2]==truth
        dist=abs(x[:,0]+1j*x[:,1]-loc)
        good=np.isfinite(x).all(1)
        table[name]=np.column_stack([good&level&(dist<=3.),good&level&(dist<=5.),
                      level,good&(dist<=5.),transition,good,dist])
    return route,table


def impact(a,b,route):
    delta=a.astype(int)-b.astype(int)
    grouped=np.bincount(route,weights=delta)
    count=np.bincount(route)
    sample=np.random.default_rng(71420).integers(len(grouped),size=(4000,len(grouped)))
    pct=100*grouped[sample].sum(1)/count[sample].sum(1)
    return dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                delta_pp=round(100.*float(delta.mean()),4),
                routes_better=int((grouped>0).sum()),routes_worse=int((grouped<0).sum()),
                routes_equal=int((grouped==0).sum()),
                route_resample_pp=np.percentile(pct,[2.5,97.5]).round(4).tolist())


def summary(rows):
    codes={}
    route=np.concatenate([np.full(len(a['baseline']),codes.setdefault(r,len(codes))) for r,a in rows])
    combined={k:np.vstack([a[k] for _,a in rows]) for k in rows[0][1]}
    out={}
    for name,v in combined.items():
        p3,p5,f,h,turn,ok=v[:,:6].astype(bool).T
        dist=v[:,6]
        out[name]=dict(references=len(p3),pass3=int(p3.sum()),pass5=int(p5.sum()),
            floor_count=int(f.sum()),horizontal5=int(h.sum()),missing=int((~ok).sum()),
            changes_joint=int((p5&turn).sum()),changes=int(turn.sum()),
            wrong_xy_only=int((ok&f&~h).sum()),wrong_floor_only=int((ok&~f&h).sum()),
            wrong_both=int((ok&~f&~h).sum()),median_m=round(float(np.median(dist[ok])),3),
            p90_m=round(float(np.percentile(dist[ok],90)),3))
        for base in (['baseline','local'] if name=='augmented' else ['baseline']):
            out[name]['vs_'+base]={f'{r}m':impact(v[:,j],combined[base][:,j],route)
                                   for j,r in enumerate([3,5])}
    return out


def main():
    fit=json.loads((ROOT/'walking-fit.json').read_text('utf8'))
    cfg={k:hashfile(HERE/k) for k in SOURCES}
    meta={'experiment':'Eulji sample transfer to repeated IPIN development walks',
          'training':fit,'source_sha256':cfg,'modes':{}}
    jobs=list(pm.jobs())
    for mode in pm.MODES:
        data=[]; counts=Counter()
        for j,job in enumerate(jobs):
            d,view,acc=predict_walk(job,mode)
            counts.update(acc)
            data.append(score_walk(job,d,view))
            if j%15==0:print(mode,j+1,flush=True)
        combined=summary(data)
        slices={'all':combined}
        for yr in fit['training']:
            slices[yr]=summary([r for r in data if r[0][0]==yr])
        slices['hand_protocol']=summary([r for r in data if r[0][0] in ('2018','2019')])
        for yr,values in slices.items():
            if yr=='hand_protocol':continue
            for key in ('references','pass5','pass3','floor_count','changes_joint','missing'):
                if values['baseline'][key]!=REF[mode]['scores'][yr]['selected'][key]:
                    raise ValueError('Published baseline mismatch '+str((yr,key)))
        print(mode,counts,flush=True)
        for k,v in combined.items():
            print(k,v['pass3'],v['pass5'],v['floor_count'],v['changes_joint'],v['vs_baseline']['5m'],flush=True)
        meta['modes'][mode]={'exposure':dict(counts),'scores':slices}
        (ROOT/'walking-aggregate.json').write_text(json.dumps(meta,indent=2,allow_nan=False),'utf8')
    if any(cfg[k]!=hashfile(HERE/k) for k in SOURCES):
        raise ValueError('Source change during evaluation')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
