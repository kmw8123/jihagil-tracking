"""Paired scoring. No marker timing or geometry reaches the decoder."""
from collections import Counter,defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from paired.score import tables,evaluate
from recorder_channels.evaluate import points,success,paired
from heldout_sources import ipin2017 as release
from . import infer,coverage,policy,site17
from .train import code,p,dump,jsonfile,HERE


def version():
    return infer.version()|code('inputs.json','coverage.py','evaluate.py','../tracking/train.py',
        '../signal_match/score.py','../paired/score.py','../tracking/evaluate.py','../recorder_channels/evaluate.py')


def truth(site,i):
    if site in site17.SITES:
        name=site17.codes(site,'validation')[i]
        with np.load(release.SITE/'validation'/(name+'.npz'),allow_pickle=False) as f:
            return f['POSI']
    with np.load(p.pm.source((site,'validation',i)),allow_pickle=False) as f:
        return f['POSI']


def labels(site,y,idx):
    masks=idx.classify(y)
    if not (np.stack(list(masks.values())).sum(0)==1).all():
        raise ValueError('Coverage bins changed')
    masks['novel']=~masks['adjacent']
    masks['change']=np.diff(y[:,3])!=0
    masks['below']=y[1:,3]<0
    if site not in site17.SITES:
        masks['hand']=np.full(len(y)-1,site in ('2018','2019'))
    else:
        masks['unrepeated_walk']=np.full(len(y)-1,site!='CAR')
    return masks


def motion(s,view):
    if not np.array_equal(s[:,2],view[:,2],equal_nan=True) or not np.array_equal(
            np.isfinite(s),np.isfinite(view)) or not np.array_equal(s[0],view[0],equal_nan=True):
        raise ValueError('Invalid floor, first point or missing value')
    z=policy.xy(view)
    def count(step):
        v=z[step:]-z[:-step]
        a,b=v[:-step],v[step:]
        ok=(abs(a)>.25*step)&(abs(b)>.25*step)
        return int((ok&((a*b.conjugate()).real<-.5*abs(a)*abs(b))).sum())
    active=np.flatnonzero(np.isfinite(z))
    if len(active)>1:
        rate=abs(np.diff(z[active]))/np.diff(active)
        if rate.max()>1.50001:
            raise ValueError('Speed limit exceeded')
    return Counter(ticks=len(s),reverse=count(1),reverse_2s=count(4),missing=int((~np.isfinite(z)).sum()))


def grade(norm,views,mask):
    ok=success(norm)
    old=ok[mask]
    counts=dict(n=len(old),levels=int(norm[mask,1].sum()),pass5={})
    for k,x in views.items():
        hit=success(x)[mask]
        counts['pass5'][k]=int(hit.sum())
    return counts


def summary(rows,route,subsets,site,stats):
    data={k:np.vstack(x) for k,x in rows.items()}
    norm=data['baseline']
    scores={k:tables(x) for k,x in data.items()}
    diff={k:paired(norm,x,np.array(route)) for k,x in data.items()}
    masks={k:np.concatenate(v) for k,v in subsets.items()}
    for name in sorted(set(site)):
        masks[name]=np.array(site)==name
    groups={k:grade(norm,data,h) for k,h in masks.items()}
    return dict(scores=scores,paired=diff,groups=groups,motion=stats,routes=len(set(route)))


def check_cut(fn,s,v,values,views,masks,n):
    if n<=0 or n>len(v):
        raise ValueError('Bad replay prefix')
    small={k:a[:(n+1)//2] for k,a in values.items()}
    out,active=fn(s[:n],v[:n],small)
    for left,right in ((views,out),(masks,active)):
        if set(left)!=set(right) or any(not np.array_equal(x[:n],right[k],equal_nan=True) for k,x in left.items()):
            raise ValueError('Lookahead in display')


def compare(mode,files,fn,all_cuts=False):
    rows=defaultdict(list)
    primary=p.ready()
    ext=site17.ready()
    route,ids,site_ids=[],{},[]
    stats=defaultdict(Counter)
    subsets=defaultdict(list)
    checks=walks=0
    outside=mode=='external'
    for site in (site17.SITES if outside else p.YEARS):
        train=site17.training(site,ext) if outside else p.train(site,primary)
        cover=None
        count=len(site17.codes(site,'validation')) if outside else infer.rec.N[site]
        for i in range(count):
            w=infer.get(site,i,mode,files)
            s,v=w['s'],w['v']
            values={k:w[k] for k in ('z','score','strength')}
            views,active=fn(s,v,values)
            for key,x in views.items():
                stats[key].update(motion(s,x))
                if key in active:
                    stats[key]['requests']+=int(active[key].sum())
            # Only start scoring after this entire trajectory has been produced.
            y=truth(site,i)
            if cover is None:
                cover=coverage.Coverage(train,w['origin'])
            for key,mask in labels(site,y,cover).items():
                subsets[key].append(mask)
            cuts=w['t'].searchsorted(y[1:,0],side='right') if all_cuts else [len(v)//2]
            for n in cuts:
                check_cut(fn,s,v,values,views,active,n)
                checks+=1
            for key,x in views.items():
                rows[key].append(evaluate(w['t'],x,y,w['origin']))
            key=points(y)
            route.extend([ids.setdefault((site,min(key,key[::-1])),len(ids))]*(len(y)-1))
            site_ids.extend([site]*(len(y)-1))
            walks+=1
    out=summary(rows,route,subsets,site_ids,stats)
    out.update(walks=walks,checks=checks)
    for key,r in out['scores'].items():
        d=out['paired'][key]['5']
        print(mode,key,r['pass3'],r['pass5'],r['changes_joint'],d['gain'],d['loss'],
              out['groups']['novel']['pass5'][key],out['motion'][key]['reverse'],flush=True)
    return out


def main():
    sig=version()
    files=infer.frozen()
    report={}
    for mode in infer.MODES:
        def choose(s,v,r):
            return policy.choose(s,v,r,mode=='research')
        report[mode]=compare(mode,files,choose,all_cuts=True)
        base=report[mode]['scores']['baseline']
        if mode!='external':
            ref=(jsonfile(HERE.parent/'radio_shadow/display.json')['scores']['gentle'] if mode=='research'
                 else jsonfile(HERE.parent/'radio_shadow/live.json')['scores'])
            if any(base[tag]!=ref[tag] for tag in ('pass3','pass5','changes_joint','floor_count','missing')):
                raise ValueError('Baseline changed')
    if sig!=version() or files!=infer.frozen():
        raise ValueError('Replays changed')
    dump(HERE/'metrics.json',dict(source=sig,modes=report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
