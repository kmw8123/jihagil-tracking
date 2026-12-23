"""Train five route rankers, never fitting the ranker on the building it displays."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import train as tr
from survey_mix import survey as session
from . import HERE, LOCAL as ROOT, SITES, read, save, stamp, check, digest

LOCAL = ROOT/'held'
INDEX = LOCAL/'index.json'
sv = tr.sv
MODES = ('research', 'phone')
LIMITS = dict(research=.22, phone=.12)


def version():
    return stamp('__init__.py held.py ../history_rank/train.py ../history_rank/survey.py '
                 '../history_rank/fit.json ../history_rank/survey.json ../history_rank/estimator.py '
                 '../route_transfer/online.py ../survey_mix/survey.py ../survey_mix/survey.json')


def path(site, i):
    check(site in SITES and type(i) is int and 0 <= i < sv.rt.p.N[site], 'Training only')
    return LOCAL/f'{site}-{i}.npz'


def ready():
    doc = read('held')
    check(doc['source'] == version() and digest(INDEX) == doc['index'], 'Stale held screens')
    idx = json.loads(INDEX.read_text('utf8'))
    expected = {path(s,i).name for s in SITES for i in range(sv.rt.p.N[s])}
    check(set(idx) == expected and len(idx) == 311, 'Missing training screens')
    return idx


def load(site, i, idx):
    f = path(site,i)
    check(idx[f.name] == digest(f), 'Training screen changed')
    with np.load(f,allow_pickle=False) as file:
        x = dict(file)
    check(set(x) == {'t',*MODES} and x['t'].ndim == 1 and np.all(np.diff(x['t'])>0)
          and all(x[k].shape == (len(x['t']),3) for k in MODES), 'Bad screen shape')
    return x


def collect(files, original):
    prior = read('../history_rank/fit')
    check(prior['source'] == tr.version() and prior['sklearn'] == tr.sklearn_version
          and tuple(sv.SITES) == tuple(SITES), 'Different reference training')
    examples = {}
    for site in sv.SITES:
        stats = {mode:Counter() for mode in MODES}
        blocks = []
        for i,w in enumerate(sv.rt.p.train(site,files)):
            h = sv.load(site,i,original)
            for mode in MODES:
                rows,counts = tr.examples(w,h,mode)
                if rows is not None:
                    blocks.append(rows)
                stats[mode].update(counts)
        check(stats == prior['sites'][site], 'Training counts changed')
        examples[site] = tuple(np.concatenate(col) for col in zip(*blocks,strict=True))
        print('Prepared',site,len(examples[site][0]),flush=True)
    return examples


def training_sites(held):
    check(held in SITES, 'Unexpected training site')
    others = tuple(s for s in sv.SITES if s != held)
    check(len(others)==4 and set(others)==set(SITES)-{held}, 'Building overlap')
    return others


def fit(held, examples):
    blocks = [examples[s] for s in training_sites(held)]
    x,y,w = (np.concatenate(col) for col in zip(*blocks,strict=True))
    check(x.shape == (len(y),64) and len(y)+len(examples[held][0]) == 294559, 'Incomplete rows')
    model = tr.HistGradientBoostingRegressor(random_state=714352, max_iter=140, learning_rate=.07,
             max_leaf_nodes=16, l2_regularization=4., min_samples_leaf=75, early_stopping=False)
    model.fit(x,y,sample_weight=w/w.mean())
    print('Fitted',held,len(y),flush=True)
    return model,len(y)


def screen(model, h, mode):
    s, view, z, q = (h[mode+'_'+k] for k in ('s','view','z','q'))
    v = h['v']
    target,gain = tr.est.rank(model,s,view,v,z,q,mode=='research')
    out,n = tr.est.adjust(s,view,v,target,gain,LIMITS[mode],confirm=True)
    np.testing.assert_array_equal(view[:,2],out[:,2])
    return out,n


def score(w, t, display):
    y = w['mark'][1:]
    j = t.searchsorted(y[:,0],side='right')-1
    check((j>=0).all() and (y[:,0]-t[j]<=.501).all(), 'Unexpected marker time')
    d = abs(tr.est.coord(display)[j]-w['z'][1:])
    same = np.isfinite(display[j]).all(axis=1) & (display[j,2]==y[:,3])
    return Counter(marks=len(j),floor=int(same.sum()),pass3=int((same&(d<=3)).sum()),
                   pass5=int((same&(d<=5)).sum()))


def apply(site, fitted, files, original, alt):
    model, n = fitted
    idx, stats = {}, {m:Counter() for m in MODES}
    ticks = 0
    for i,w in enumerate(sv.rt.p.train(site,files)):
        feeds = dict(research=session.load(site,i,alt),phone=sv.load(site,i,original))
        displays = {}
        for mode,h in feeds.items():
            for k in ('t','v'):
                np.testing.assert_array_equal(h[k],w[k])
            displays[mode],count = screen(model,h,mode)
            stats[mode].update(active=count)
        t = w['t']
        dest = path(site,i)
        with dest.open('xb') as fd:
            np.savez(fd,t=t,**displays)
        idx[dest.name] = digest(dest)
        ticks += len(t)
        for mode,x in displays.items():
            stats[mode].update(score(w,t,x))
    print('Displayed',site,len(idx),flush=True)
    return dict(fit_sites=training_sites(site),fit_rows=n,walks=len(idx),ticks=ticks,scores=stats),idx


def main():
    check(not LOCAL.exists() and not (HERE/'held.json').exists()
          and not LOCAL.resolve().is_relative_to(HERE.parent), 'Existing or public cache')
    source = version()
    files, original, alt = sv.rt.p.ready(), sv.ready()['files'], session.ready()
    examples = collect(files,original)
    LOCAL.mkdir(parents=True)
    sites, idx = {}, {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        models = dict(zip(SITES,pool.map(lambda s:fit(s,examples), SITES),strict=True))
    for site in SITES:
        report, entries = apply(site,models[site],files,original,alt)
        sites[site] = report
        idx.update(entries)
    totals = {m:sum((x['scores'][m] for x in sites.values()),Counter()) for m in MODES}
    ticks = sum(x['ticks'] for x in sites.values())
    check(len(idx)==311 and ticks==139021 and all(x['marks']==4032 for x in totals.values())
          and sum(x['fit_rows'] for x in sites.values())==4*294559, 'Coverage changed')
    check(source==version() and files==sv.rt.p.ready() and original==sv.ready()['files']
          and alt==session.ready(), 'Changed sources')
    with INDEX.open('x',encoding='utf8') as stream:
        json.dump(idx,stream,sort_keys=True)
    save('held',dict(source=source,sites=sites,total=totals,ticks=ticks,walks=len(idx),
                     sklearn=tr.sklearn_version,index=digest(INDEX)))
    check(idx==ready(), 'Index mismatch')
    print(totals)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
