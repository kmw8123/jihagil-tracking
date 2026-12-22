"""Score only verified development replays. Export no paths, locations or time series."""
from collections import Counter
import json
import numpy as np
from . import replay
from .replay import ROOT,HERE,N,OUT,MODES,geo,sha
from paired.score import tables,evaluate
from corridor_axis.map import measured


def success(rows,radius=5.):
    return (rows[:,1]==1)&(rows[:,0]<=radius)


def paired(first,second,groups):
    if len(first)!=len(second) or len(groups)!=len(first):
        raise ValueError('Mismatched rows')
    result={}
    for radius in (3,5):
        delta=success(second,radius).astype(int)-success(first,radius)
        sums=np.bincount(groups,weights=delta)
        count=np.bincount(groups)
        draws=np.random.default_rng(71420).integers(len(count),size=(4000,len(count)))
        change=100.*sums[draws].sum(1)/count[draws].sum(1)
        result[str(radius)]=dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()),
            better_routes=int((sums>0).sum()),worse_routes=int((sums<0).sum()),
            delta_pp=round(100.*float(delta.mean()),4),
            resample_pp=np.percentile(change,[2.5,97.5]).round(4).tolist())
    return result


def read_cache():
    saved=json.loads((OUT/'manifest.json').read_text('utf8'))
    required={replay.file(y,i).name for y,n in N.items() for i in range(n)}
    if (saved['source']!=replay.signature() or set(saved['files'])!=required
            or saved['ticks']!=56533 or saved['checks']!=20):
        raise ValueError('Incomplete or stale computation')
    return saved


def points(y):
    return tuple(map(tuple,np.round(y[:,1:4],7)))


def validation_control(year):
    raw=json.loads((ROOT/'gps_influence'/'summary.json').read_text('utf8'))
    return raw[year]['plain']['groups']['all']


def check_history(year,scores):
    evidence=validation_control(year)
    full,masked=(success(scores[k]) for k in ('both','rotation'))
    current=dict(n=len(full),normal=int(full.sum()),masked=int(masked.sum()),
                 gained=int((~full&masked).sum()),lost=int((full&~masked).sum()))
    if current!=evidence:
        raise ValueError(('Different baseline',year,current,evidence))


def compute():
    saved=read_cache()
    displays=(*MODES,*(m+'_safe' for m in MODES),'start','gnss_5s')
    scores={m:[] for m in displays}
    counts={}
    masks=[]
    ids={}
    routes=[]
    places=set()
    for year,n in N.items():
        count=Counter()
        training=set()
        for z in measured(year):
            training.update(points(z))
        for i in range(n):
            path=replay.file(year,i)
            if sha(path)!=saved['files'][path.name]:
                raise ValueError('Modified output')
            with np.load(path,allow_pickle=False) as f:
                t=f['t']
                views={k:f[k] for k in displays}
                pressure=bool(f['pressure'].item())
                count.update(records=1,ticks=len(t),prefix_checks=int(f['checks']),
                    usable=int(f['usable']),gps_ticks=int(f['gps_ticks']),gps_records=int(f['gps_ticks']>0),
                    ahrs_records=int(f['ahrs_ticks']>0),pressure_records=int(pressure))
            for k in MODES:
                for name in (k,k+'_safe'):
                    np.testing.assert_array_equal(views[name][:,2],views['both'][:,2])
            with np.load(replay.source(year,i),allow_pickle=False) as f:
                y=f['POSI']
            np.testing.assert_allclose(t,np.arange(1,len(t)+1)*.5+y[0,0],atol=1.e-8,rtol=0.)
            z=points(y)
            route=year,min(z,z[::-1])
            routes.extend([ids.setdefault(route,len(ids))]*(len(y)-1))
            places.update((year,p) for p in z[1:])
            flag=lambda b:np.full(len(y)-1,b,dtype=bool)
            masks.append(dict(all=flag(True),hand_protocol=flag(year in ('2018','2019')),
                no_pressure=flag(not pressure),pressure=flag(pressure),
                floor_change=np.diff(y[:,3])!=0,below_zero=y[1:,3]<0.,
                after_60s=y[1:,0]-y[0,0]>60.,new_location=np.array([p not in training for p in z[1:]]),
                **{k:flag(year==k) for k in N}))
            for name,v in views.items():
                scores[name].append(evaluate(t,v,y,geo(year)[0]['origin']))
        counts[year]=count
        totals={k:np.vstack(v[-n:]) for k,v in scores.items()}
        check_history(year,totals)
        print(year,[(k,tables(totals[k])['pass5']) for k in displays],flush=True)
    joined={k:np.vstack(v) for k,v in scores.items()}
    routes=np.asarray(routes)
    check_history('all',joined)
    if (len(routes),len(ids),len(places))!=(691,25,163):
        raise ValueError('Different validation roster')
    groups={}
    for name in masks[0]:
        selector=np.concatenate([m[name] for m in masks])
        groups[name]={k:tables(v[selector]) for k,v in joined.items()}
    totals=sum(counts.values(),Counter())
    if (totals['records'],totals['ticks'],totals['prefix_checks'],totals['gps_ticks'])!=(63,56533,20,13848):
        raise ValueError('Different measurements')
    if (groups['all']['start']['pass5'],groups['all']['default']['level_changes'],
            groups['new_location']['both']['references'])!=(32,98,6):
        raise ValueError('Different reference points')
    comparisons={}
    for first,second in [('default','gps'),('default','rotation'),('default','both'),
                          ('rotation','both'),*((k,k+'_safe') for k in MODES)]:
        comparisons[first+'_to_'+second]=paired(joined[first],joined[second],routes)
    return dict(code=saved['source'],score=sha(HERE/'evaluate.py'),measurements=totals,years=counts,
                places=len(places),routes=len(ids),groups=groups,comparisons=comparisons)


def main():
    report=compute()
    for k,a in report['groups']['all'].items():
        print(k,a['pass3'],a['pass5'],a['floor_count'],a['changes_joint'],a['median_m'],a['p90_m'])
    path=HERE/'metrics.json'
    if path.is_file():
        prior=json.loads(path.read_text('utf8'))
        # A new source version must reproduce every existing measurement and comparison.
        if set(prior)!=set(report) or any(prior[k]!=report[k] for k in prior if k not in ('code','score')):
            raise ValueError('Previous aggregate drift')
    if not path.is_file() or prior!=report:
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    main()
