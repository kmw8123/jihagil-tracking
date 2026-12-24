"""Freeze full development screens before the first scoring reference is opened."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy
from altitude_transfer.pressure import require
from paired.score import evaluate,tables
from signal_match.score import seq,undirected
from route_transfer import site17 as site
from route_transfer.evaluate import truth
from temporal_vote import landing
from corridor_posterior.evaluate import display as activity
from . import model

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'aggregate.json'
WEIGHTS = HERE/'training.json'
REFERENCE = HERE.parent/'temporal_vote/landing.json'


def stamp(paths):
    return {p:sha256((HERE/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths.split()}


def source():
    return stamp('model.py PLAN.md ../signal_sequence/history.py ../survey_reverse/train.py '
                 '../route_transfer/site17.py ../slot_signal/extract.py')


def version():
    return source()|stamp('study.py training.json ../temporal_vote/landing.py ../temporal_vote/landing.json '
            '../temporal_vote/landing-freeze.json ../temporal_vote/combine.py ../route_transfer/evaluate.py '
            '../tracking/evaluate.py ../paired/score.py ../signal_match/score.py ../corridor_posterior/evaluate.py')


def save(path,doc):
    if path.exists():
        require(json.loads(path.read_text('utf8'))==doc,'Different saved document')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write('\n')


def train():
    before = source()
    index = site.ready()
    rows = {s:site.training(s,index) for s in site.SITES}
    models,weights = model.train(rows)
    train_routes = {(s,undirected(seq(w['mark']))) for s in rows for w in rows[s]}
    require(before==source() and weights['counts']['surveys']==25,'Changed training data')
    doc = dict(source=before,**weights,numpy=np.__version__,scipy=scipy.__version__)
    save(WEIGHTS,doc)
    print('Trained two survey models',doc['counts'],flush=True)
    return models,train_routes,index


def validate_display(base,a):
    np.testing.assert_array_equal(base[:,2],a[:,2])
    np.testing.assert_array_equal(np.isfinite(a),np.isfinite(base))
    np.testing.assert_array_equal(a[0],base[0])
    ok = np.flatnonzero(np.isfinite(a).all(1))
    require((np.linalg.norm(np.diff(a[ok,:2],axis=0),axis=1)<=1.50001*np.diff(ok)).all(),
            'Display speed exceeded')


def prepare(models,index):
    outputs = []
    totals = Counter()
    status = defaultdict(Counter)
    for s,i,d,views in landing.frozen():
        w = site.load(s,site.codes(s,'validation')[i],index)
        np.testing.assert_array_equal(d['t'],w['t'])
        np.testing.assert_allclose(d['origin'],w['origin'],atol=1.e-7,rtol=0)
        b = views['protected']
        n = len(b)//2
        obs = model.inputs(w,len(b))
        full = model.estimate(obs,b,models[s])
        prefix = model.estimate(model.inputs(w,n),b[:n],models[s])
        out = {'protected':b}
        totals.update(ticks=len(b),missing=int((~np.isfinite(b).all(1)).sum()),walks=1)
        status['protected'].update(activity(b,b))
        for k,offset in full.items():
            np.testing.assert_allclose(prefix[k],offset[:n],atol=1.e-7,rtol=0.,equal_nan=True)
            q,count = model.display(b,offset)
            early,_ = model.display(b[:n],prefix[k])
            np.testing.assert_allclose(q[:n],early,atol=1.e-7,rtol=0.,equal_nan=True)
            validate_display(b,q)
            status[k].update(activity(b,q))
            status[k].update(proposals=int(np.isfinite(offset).sum()),accepted=count)
            out[k] = q
        outputs.append((s,i,d,out))
    require(totals==dict(walks=9,ticks=14739,missing=13),'Unexpected walk coverage')
    return outputs,dict(status)


def summary(a,b):
    require(a.shape==b.shape and np.array_equal(a[:,1:],b[:,1:]) and
            np.array_equal(np.isfinite(a),np.isfinite(b)),'Unpaired indices')
    d = tables(b)
    core = {k:d[k] for k in ('references','pass3','pass5','floor_count','missing',
                              'level_changes','changes_joint','median_m','p90_m')}
    active = np.isfinite(b[:,0])
    core['mean_m'] = round(float(b[active,0].mean()),5) if active.any() else None
    for k in (3,5):
        old = (a[:,0]<=k)&(a[:,1]==1)
        new = (b[:,0]<=k)&(b[:,1]==1)
        core['gain'+str(k)] = int((new&~old).sum())
        core['loss'+str(k)] = int((old&~new).sum())
    return core


def grade(outputs,train_routes):
    groups = defaultdict(list)
    scores = defaultdict(list)
    order = {}
    for s,i,data,views in outputs:
        require(i in range(len(site.codes(s,'validation'))),'Development only')
        y = truth(s,i)
        route = (s,undirected(seq(y)))
        changed = np.diff(y[:,3])!=0
        key = order.setdefault(route,len(order))
        for tag,yes in [('all',True),('overlap',route in train_routes),('other',route not in train_routes),
                        ('single',not changed.any()),('multiple',changed.any())]:
            groups[tag].append(np.full(len(changed),yes,bool))
        groups['first'].append(changed)
        groups['same'].append(~changed)
        groups['index'].append(np.full(len(changed),key,int))
        for name,q in views.items():
            scores[name].append(evaluate(data['t'],q,y,data['origin']))
    scores = {k:np.vstack(v) for k,v in scores.items()}
    def selected(mask):
        return {k:summary(scores['protected'][mask],v[mask]) for k,v in scores.items()}
    routes = np.concatenate(groups.pop('index'))
    return ({k:selected(np.concatenate(g)) for k,g in groups.items()},
            [selected(routes==i) for i in range(len(order))])


def verify(doc):
    trained = json.loads(WEIGHTS.read_text('utf8'))
    require(trained['source']==source() and trained['counts']['surveys']==25 and
            trained['counts']['training']==2*trained['counts']['measured'] and
            len(trained['numeric_hash'])==64 and doc['source']==version(),'Model or source changed')
    groups = doc['groups']
    require(set(groups)=={'all','first','same','single','multiple','other','overlap'}
            and len(doc['routes'])==5,'Partition changed')
    old = json.loads(REFERENCE.read_text('utf8'))['result']['groups']['all']['protected']
    ref = groups['all']['protected']
    require(ref['references']==old['points']==607 and ref['floor_count']==old['floor']==583 and
            ref['missing']==2 and ref['pass5']==old['pass5']==477 and ref['pass3']==old['pass3']==353
            and ref['changes_joint']==old['change5']==21 and ref['level_changes']==39,'Control changed')
    for group in [*groups.values(),*doc['routes']]:
        base = group['protected']
        require(set(group)=={'protected',*model.ARMS},'Incomplete comparison')
        for r in group.values():
            require(all(r[k]==base[k] for k in ('references','level_changes','floor_count','missing'))
                    and 0<=r['pass3']<=r['pass5']<=r['floor_count']<=r['references'] and
                    0<=r['changes_joint']<=r['level_changes'],'Coverage')
            for k in ('3','5'):
                old_count = base['pass'+k]
                require(old_count+r['gain'+k]-r['loss'+k]==r['pass'+k] and
                        0<=r['loss'+k]<=old_count and 0<=r['gain'+k]<=r['floor_count']-old_count,
                        'Unpaired counts')
    for arm,all_points in groups['all'].items():
        for parts in [doc['routes'],[groups['first'],groups['same']],[groups['overlap'],groups['other']],
                      [groups['single'],groups['multiple']]]:
            for k,v in all_points.items():
                if not k.endswith('_m'):
                    require(sum(row[arm][k] for row in parts)==v,'Partition mismatch')
        s = doc['activity'][arm]
        require(s['ticks']==14739 and s['gaps']==13 and
                (arm=='protected' or 0<=s['accepted']<=14739 and 0<=s['proposals']<=14739),'Display counts')


def main():
    models,known,manifest = train()
    before = version()
    rows,info = prepare(models,manifest)
    print('Screen freeze and half-prefix checks done',flush=True)
    groups,routes = grade(rows,known)
    doc = dict(source=before,groups=groups,routes=routes,activity=info)
    verify(doc)
    save(OUTPUT,doc)
    print(groups['all'],info,flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
