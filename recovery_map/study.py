"""Score post-start IPIN 2017 development landmarks only, after freezing all screens."""
from collections import defaultdict
import json
import numpy as np
from altitude_transfer.pressure import require
from route_transfer.evaluate import truth
from signal_match.score import seq,undirected
from tracking.evaluate import evaluate
from . import replay,controller

OUTPUT = replay.HERE/'aggregate.json'
ORIGINAL = replay.HERE/'../deep_relock/joint.json'


def source():
    return replay.source()|replay.stamp('freeze.json study.py ../deep_relock/joint.json '
               '../tracking/evaluate.py ../route_transfer/evaluate.py ../signal_match/score.py')


def compare(a,b):
    np.testing.assert_array_equal(a[:,1:],b[:,1:])
    np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
    valid = np.isfinite(b[:,0])
    right = b[:,1]==1
    far = right&(a[:,0]>10.)
    remaining = right&(b[:,0]>10.)
    e = b[valid,0]
    out = dict(points=len(b),missing=int((~valid).sum()),floor=int(right.sum()),
               median=round(float(np.median(e)),4),mean=round(float(e.mean()),4),
               p90=round(float(np.percentile(e,90)),4),p95=round(float(np.percentile(e,95)),4),
               over10=int(remaining.sum()),old_far=int(far.sum()),
               recovered=int((far&(b[:,0]<=5.)).sum()),
               reduced=int((far&(b[:,0]>5.)&(b[:,0]<=10.)).sum()),
               stayed=int((far&remaining).sum()),introduced=int((~far&remaining).sum()),
               far_mean=round(float(b[far,0].mean()),4) if far.any() else None)
    for radius in (3,5):
        old,new = [right&(x[:,0]<=radius) for x in (a,b)]
        suffix = str(radius)
        out['pass'+suffix] = int(new.sum())
        out['gain'+suffix] = int((new&~old).sum())
        out['loss'+suffix] = int((old&~new).sum())
    return out


def grade(rows):
    frozen = json.loads(replay.FREEZE.read_text('utf8'))
    replay.verify(frozen)
    expected = [(s,i) for s in replay.old.site.SITES
                for i,_ in enumerate(replay.old.site.codes(s,'validation'))]
    require(expected==[(s,i) for s,i,_,_ in rows] and replay.signature(rows)==frozen['signature']
            and all(not q.flags.writeable for *_,v in rows for q in v.values()),'Unfrozen output')
    scores = defaultdict(list)
    keys = {}
    order = []
    gyro = []
    multi = []
    for s,i,d,views in rows:
        y = truth(s,i)
        route = keys.setdefault((s,undirected(seq(y))),len(keys))
        order.extend([route]*(len(y)-1))
        gyro.extend([d['gyro']]*(len(y)-1))
        multi.extend([np.any(np.diff(y[:,3])!=0)]*(len(y)-1))
        for k,v in views.items():
            scores[k].append(evaluate(d['t'],v,y,d['origin']))
    x = {k:np.vstack(v) for k,v in scores.items()}
    b = x['weak_hybrid']
    change = b[:,2]==1
    g,m = np.array(gyro),np.array(multi)
    masks = dict(all=np.ones(len(g),bool),gyro=g,without=~g,first=change,same=~change,single=~m,multi=m)
    def group(mask):
        return {k:compare(b[mask],v[mask]) for k,v in x.items()}
    return {k:group(mask) for k,mask in masks.items()},[group(np.array(order)==i) for i in range(len(keys))]


def verify(doc):
    replay.verify(json.loads(replay.FREEZE.read_text('utf8')))
    require(doc['source']==source() and len(doc['routes'])==5,'Sources')
    old = json.loads(ORIGINAL.read_text('utf8'))['results']['weak_hybrid']
    g = doc['groups']
    ref = g['all']['weak_hybrid']
    require(all(ref[k]==v for k,v in old.items() if k in ref) and
            ref['pass5']==520 and ref['pass3']==428 and ref['over10']==26 and
            g['first']['weak_hybrid']['pass5']==28 and g['first']['weak_hybrid']['points']==39,'Control')
    for section in [*g.values(),*doc['routes']]:
        require(set(section)==set(controller.ARMS),'Missing comparison')
        base = section['weak_hybrid']
        for row in section.values():
            require(all(row[k]==base[k] for k in ('points','floor','missing','old_far')) and
                    0<=row['pass3']<=row['pass5']<=row['floor']<=row['points']-row['missing'],'Coverage')
            require(row['recovered']+row['reduced']+row['stayed']==base['over10'] and
                    row['stayed']+row['introduced']==row['over10'],'Long-error accounting')
            for k in ('3','5'):
                old = base['pass'+k]
                require(old+row['gain'+k]-row['loss'+k]==row['pass'+k] and
                        0<=row['gain'+k]<=row['floor']-old and 0<=row['loss'+k]<=old,'Paired counts')
    for k,r in g['all'].items():
        for parts in (doc['routes'],[g['gyro'],g['without']],[g['multi'],g['single']],[g['first'],g['same']]):
            for key,v in r.items():
                if type(v) is int:
                    require(sum(p[k][key] for p in parts)==v,'Subset sums')


def run(rows):
    stamp = source()
    groups,routes = grade(rows)
    doc = dict(source=stamp,groups=groups,routes=routes)
    verify(doc)
    replay.old.save(OUTPUT,doc)
    for k,r in groups['all'].items():
        print(k,r,flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        run(replay.prepare(True))
