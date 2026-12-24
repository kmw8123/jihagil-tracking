"""Matched development audit after freezing all displays."""
from collections import Counter,defaultdict
import json
import numpy as np

from altitude_transfer.pressure import require,switches
from altitude_transfer.study import compare,latency
from paired.score import evaluate
from signal_match.score import seq,undirected
from route_transfer.evaluate import truth
from . import fit,replay,controller

OUTPUT = fit.HERE/'aggregate.json'


def source():
    return replay.source()|fit.stamp('study.py freeze.json ../turn_register/pace-scores.json '
              '../paired/score.py ../altitude_transfer/study.py ../signal_match/score.py '
              '../route_transfer/evaluate.py ../tracking/evaluate.py')


def check_freeze(rows):
    doc = json.loads(replay.FREEZE.read_text('utf8'))
    replay.verify(doc)
    expected = [(s,i) for s in fit.site.SITES for i,_ in enumerate(fit.site.codes(s,'validation'))]
    require([(s,i) for s,i,_,_ in rows]==expected and replay.signature(rows)==doc['signature'] and
            all(not a.flags.writeable for _,_,d,v in rows for a in (*v.values(),d['aux'])),
            'No unsealed or unknown input')


def grade(rows,arms=controller.ARMS):
    check_freeze(rows)
    stats = defaultdict(Counter)
    activity = defaultdict(Counter)
    tables = defaultdict(list)
    parts = defaultdict(list)
    unlocated = Counter()
    ids = {}
    order = []
    for s,i,d,views in rows:
        y = truth(s,i)
        t = d['t']
        n = len(y)-1
        route = ids.setdefault((s,undirected(seq(y))),len(ids))
        order.extend([route]*n)
        first = np.diff(y[:,3])!=0
        next_same = np.r_[False,first[:-1]]&~first
        multiple = d['multi']
        has = d['pressure']
        for label,ok in [('all',True),('multi',multiple),('single',not multiple),
                         ('wet',multiple and has),('dry',multiple and not has)]:
            parts[label].append(np.full(n,ok,bool))
        for key,mask in [('first',first),('same',~first),('following',next_same),
                         ('wet_first',first&has),('dry_first',first&(not has))]:
            parts[key].append(mask)
        for name in arms:
            r = views[name]
            e = evaluate(t,r,y,d['origin'])
            tables[name].append(e)
            activity[name].update(switches(r[:,2]))
            activity[name].update(latency(t,r[:,2],y,e[:,1]))
            for key,take in [('pressure',multiple and has),('without',multiple and not has)]:
                if take:
                    stats[key+'/'+name].update(switches(r[:,2]))
            if name=='inertial':
                missing = ~np.isfinite(e[:,0])
                index = t.searchsorted(y[1:,0],side='right')-1
                eligible = missing&(index>=0)&(y[1:,0]-t[index]<=.501)
                fallback = d['aux'][index]
                unlocated.update(missing=int(missing.sum()),available=int((eligible&np.isfinite(fallback)).sum()),
                                 correct=int((eligible&(fallback==y[1:,3])).sum()))
    scores = {k:np.vstack(v) for k,v in tables.items()}
    b = scores['inertial']
    def group(mask):
        return {k:compare(b[mask],q[mask]) for k,q in scores.items()}
    groups = {k:group(np.concatenate(matches)) for k,matches in parts.items()}
    routes = [group(np.array(order)==j) for j in range(len(ids))]
    cap = {k:dict(xy3=int((b[m,0]<=3.).sum()),xy5=int((b[m,0]<=5.).sum()))
           for k,mask in parts.items() for m in [np.concatenate(mask)]}
    return dict(groups=groups,routes=routes,activity=dict(activity),by_pressure=dict(stats),
                upper=cap,auxiliary=unlocated)


def verify(doc,arms=controller.ARMS):
    if arms==controller.ARMS:
        require(doc['source']==source(),'Changed code')
    frozen = json.loads(replay.FREEZE.read_text('utf8'))
    replay.verify(frozen)
    old = json.loads((fit.HERE/'../turn_register/pace-scores.json').read_text('utf8'))['result']
    ref = old['groups']['all']['inertial']
    g = doc['groups']
    require(len(doc['routes'])==5 and set(g)=={'all','multi','single','wet','dry','first','same','following',
                                                'wet_first','dry_first'},'Changed partition')
    b = g['all']['inertial']
    require(b['floor']['old']==ref['floor']==585 and b['joint3']['old']==ref['pass3']==389 and
            b['joint5']['old']==ref['pass5']==501 and b['missing']==ref['missing']==2 and
            doc['upper']['all']['xy5']==ref['horizontal5']==519 and
            g['first']['inertial']['floor']['old']==28 and
            g['first']['inertial']['joint5']['old']==ref['change5']==24,'Control')
    aux = doc['auxiliary']
    require(0<=aux['correct']<=aux['available']<=aux['missing']==2,'Provisional answers')
    for section in [*g.values(),*doc['routes']]:
        require(set(section)==set(arms),'Arms')
        for k,r in section.items():
            require(0<=r['joint3']['new']<=r['joint5']['new']<=r['floor']['new']<=r['n']-r['missing'],
                    'Outcomes')
            for key in ('floor','joint3','joint5'):
                p = r[key]
                require(p['old']==section['inertial'][key]['old'] and
                        p['old']+p['gain']==p['new']+p['loss'] and 0<=p['loss']<=p['old'] and
                        0<=p['gain']<=r['n']-r['missing']-p['old'],'Counts')
    for k in arms:
        a = doc['activity'][k]
        require(g['all'][k]['n']==607 and a['first']==g['first'][k]['n']==39 and
                a['hit']==g['first'][k]['floor']['new'] and 0<=a['returns10']<=a['switches'] and
                a['hit']+a['by10']+a['not_seen']+a['censored']==a['first'],'Activity')
        if k in controller.ARMS:
            require(all(a[h]==frozen['activity'][k][h] for h in ('switches','returns10')),'Replay activity')
        for key,r in g.items():
            cap = doc['upper'][key]
            require(r[k]['joint3']['new']<=cap['xy3'] and r[k]['joint5']['new']<=cap['xy5'],
                    'Fixed XY bound')
        for total,units in [('all',[g['first'],g['same']]),('all',[g['multi'],g['single']]),
                            ('all',doc['routes']),('multi',[g['wet'],g['dry']]),
                            ('first',[g['wet_first'],g['dry_first']])]:
            for key in ('floor','joint3','joint5'):
                for field,v in g[total][k][key].items():
                    require(sum(r[k][key][field] for r in units)==v,'Subset sums')


def report(doc):
    for k,p in doc['groups']['all'].items():
        first = doc['groups']['first'][k]
        print(k,p,'first',[first[key]['new'] for key in ('floor','joint3','joint5')],doc['activity'][k],
              flush=True)
    print('Auxiliary',doc['auxiliary'],flush=True)


def main():
    rows = replay.prepare()
    before = source()
    doc = dict(source=before,**grade(rows))
    verify(doc)
    fit.previous.freeze(OUTPUT,doc)
    report(doc)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
