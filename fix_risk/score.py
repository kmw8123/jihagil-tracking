"""Open only development markers, after all three displays have been sealed."""
from collections import defaultdict,Counter
import numpy as np
from magnetic_visits.strata import recent
from route_transfer import evaluate as ev, infer
from . import predict
from .train import YEARS,HERE,digest,jsonfile,dump

ARMS = predict.ARMS


def totals(x):
    out = ev.tables(x)
    out.update(over10=int((np.isfinite(x[:,0])&(x[:,0]>10.)).sum()))
    return out


def summary(data, group):
    return dict(scores={k:totals(v) for k,v in data.items()},
                paired={key:ev.paired(data[a],data[b],group)
                        for key,a,b in [('on_gate','on','gate'),('off_gate','off','gate'),
                                        ('off_on','off','on')]})


def main():
    files = predict.frozen()
    rows = defaultdict(list)
    ids,groups = {},[]
    strata = defaultdict(list)
    stats = defaultdict(Counter)
    context = Counter()
    walk_compare = Counter()
    for site in YEARS:
        for i in range(infer.rec.N[site]):
            path = predict.dest(site,i)
            if files[path.name]!=digest(path):
                raise ValueError('Changed prediction')
            with np.load(path,allow_pickle=False) as f:
                w = dict(f)
            y = ev.truth(site,i)
            # First estimated position uses 0.5 seconds of sensor updates.
            # The shared launch is the previous tick, not this estimate.
            with np.load(infer.p.pm.cache((site,'validation',i),'full'),allow_pickle=False) as cache:
                np.testing.assert_allclose(cache['start'],y[0],rtol=0,atol=1.e-7)
            np.testing.assert_allclose(w['t'][0],y[0,0]+.5,rtol=0,atol=1.e-7)
            for k in ARMS:
                stats[k].update(ev.motion(w[k],w[k]))
            pts = ev.points(y)
            uid = ids.setdefault((site,min(pts,pts[::-1])),len(ids))
            groups.extend([uid]*(len(y)-1))
            for key in ARMS:
                error = ev.evaluate(w['t'],w[key],y,w['origin'])
                rows[key].append(error)
            delta = int(ev.success(rows['gate'][-1]).sum())-int(ev.success(rows['on'][-1]).sum())
            walk_compare.update(['better' if delta>0 else 'worse' if delta<0 else 'same'])
            masks = dict(change=np.diff(y[:,3])!=0, below=y[1:,3]<0,
                         handheld_protocol=np.full(len(y)-1,site in ('2018','2019')))
            for yr in YEARS:
                masks[yr] = np.full(len(y)-1,site==yr)
            with np.load(infer.rec.source(site,i),allow_pickle=False) as f:
                masks['gap30'] = ~recent(y[1:,0],f['GNSS'],30.)
            for key,mask in masks.items():
                strata[key].append(mask)
            offset = np.linalg.norm(w['gate'][:,:2]-w['on'][:,:2],axis=1)
            context.update(walks=1, ticks=len(offset),moved_1m=int((offset>=1.).sum()),
                           moved_5m=int((offset>=5.).sum()),moved_10m=int((offset>=10.).sum()))
    x = {k:np.vstack(v) for k,v in rows.items()}
    expected = jsonfile(HERE.parent/'route_transfer/combined.json')['modes']['research']['scores']
    if ev.tables(x['on'])!=expected or len(ids)!=25:
        raise ValueError('Prior aggregate mismatch')
    groups = np.asarray(groups)
    out = summary(x,groups)
    strata_summary = {}
    for key,masks in strata.items():
        m = np.concatenate(masks)
        if not m.any():
            strata_summary[key] = dict(n=0)
            continue
        strata_summary[key] = {k:{field:val for field,val in totals(v[m]).items()
                          if field in ('references','floor_count','pass5','pass3','over10','p90_m')}
                               for k,v in x.items()}
    out.update(source={k:digest(HERE/k) for k in ('score.py','predictions.json',
                '../route_transfer/evaluate.py','../paired/score.py','../recorder_channels/evaluate.py')},
               routes=len(ids),by_walk=walk_compare,context=context,motion=stats,groups=strata_summary)
    dump(HERE/'scores.json',out)
    for k,v in out['scores'].items():
        print(k,v['pass3'],v['pass5'],v['p90_m'],v['over10'],stats[k])
    print('gate vs on',out['paired']['on_gate'],dict(walk_compare))


if __name__=='__main__':
    main()
