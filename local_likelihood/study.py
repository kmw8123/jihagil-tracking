"""Grade only the complete, frozen, paired development outputs."""
from collections import defaultdict
import json
import numpy as np
from altitude_transfer.pressure import require
from local_radio17 import study as prior
from paired.score import evaluate
from signal_match.score import seq,undirected
from route_transfer import site17 as site
from route_transfer.evaluate import truth
from . import replay

OUTPUT = replay.HERE/'aggregate.json'
PAIRS = [('single','dynamic'),('dynamic','joint'),('joint','steady'),('fused','joint'),('fused','steady')]


def source():
    return replay.source()|replay.stamp('study.py freeze.json ../local_radio17/aggregate.json '
               '../signal_match/score.py ../tracking/evaluate.py ../paired/score.py')


def pair(a,b):
    require(a.shape==b.shape and np.array_equal(a[:,2],b[:,2]) and
            np.array_equal(np.isfinite(a),np.isfinite(b)),'Unpaired measurements')
    out = {}
    for suffix,r in (('3',3.),('5',5.),('floor',np.inf)):
        old,new = [(x[:,1]==1)&(x[:,0]<=r) for x in (a,b)]
        out['gain'+suffix] = int((~old&new).sum())
        out['loss'+suffix] = int((old&~new).sum())
    return out


def summarize(a,b):
    z = np.isfinite(b[:,0])
    xy = b[z,0]
    return dict(references=len(b),missing=int((~z).sum()),floor_count=int(b[:,1].sum()),
                pass3=int(((b[:,1]==1)&(b[:,0]<=3.)).sum()),
                pass5=int(((b[:,1]==1)&(b[:,0]<=5.)).sum()),
                mean_m=round(float(xy.mean()),5) if len(xy) else None,
                p90_m=round(float(np.percentile(xy,90)),3) if len(xy) else None,**pair(a,b))


def grade(rows):
    frozen = json.loads(replay.FREEZE.read_text('utf8'))
    replay.verify(frozen)
    require(len(rows)==9 and replay.signature(rows)==frozen['signature'] and
            all(not q.flags.writeable for *_,paths in rows for q in paths.values()),'Freeze required')
    seen = set()
    score = defaultdict(list)
    ids = {}
    route = []
    multi = []
    for s,i,d,paths in rows:
        require(s in site.SITES and i in range(len(site.codes(s,'validation'))) and
                (s,i) not in seen,'Development scope')
        seen.add((s,i))
        y = truth(s,i)
        key = ids.setdefault((s,undirected(seq(y))),len(ids))
        route.extend([key]*(len(y)-1))
        multi.extend([np.any(np.diff(y[:,3]))]*(len(y)-1))
        for arm,q in paths.items():
            score[arm].append(evaluate(d['t'],q,y,d['origin']))
    x = {k:np.vstack(v) for k,v in score.items()}
    old = x['protected']
    first = old[:,2]==1
    multi = np.array(multi)
    active = np.isfinite(old[:,0])
    masks = dict(all=np.ones(len(first),bool),first=first,same=~first,single=~multi,multiple=multi,
                 floor_miss=active&(old[:,1]==0),within5=active&(old[:,0]<=5.),
                 beyond5=active&(old[:,0]>5.),beyond10=active&(old[:,0]>10.))
    def section(m):
        return {k:summarize(old[m],r[m]) for k,r in x.items()}
    comparisons = {a+'_'+b:pair(x[a],x[b]) for a,b in PAIRS}
    groups = {k:section(m) for k,m in masks.items()}
    routes = [section(np.array(route)==i) for i in range(len(ids))]
    return groups,routes,comparisons


def validate_pair(a,b,p):
    for suffix,key in [('3','pass3'),('5','pass5'),('floor','floor_count')]:
        gain,loss = p['gain'+suffix],p['loss'+suffix]
        require(a[key]+gain-loss==b[key] and 0<=loss<=a[key] and
                0<=gain<=a['references']-a['missing']-a[key],'Paired counts')


def verify(doc):
    frozen = json.loads(replay.FREEZE.read_text('utf8'))
    replay.verify(frozen)
    ref = json.loads(prior.OUTPUT.read_text('utf8'))
    prior.verify(ref)
    g = doc['groups']
    require(doc['source']==source() and len(doc['routes'])==5 and
            set(g)=={'all','first','same','single','multiple','floor_miss','within5','beyond5','beyond10'},
            'Source or groups')
    for section in [*g.values(),*doc['routes']]:
        base = section['protected']
        require(set(section)==set(replay.ARMS),'Arms')
        for k,r in section.items():
            require(0<=r['pass3']<=r['pass5']<=r['floor_count']<=r['references']-r['missing'] and
                    all(r[key]==base[key] for key in ('references','missing')),'Support')
            validate_pair(base,r,r)
            if k not in ('joint','steady'):
                require(r['gainfloor']==r['lossfloor']==0,'Changed floor')
        require(section['joint']['floor_count']==section['steady']['floor_count'],'Joint floor')
    for name in ('all','first','same','single','multiple'):
        for k in ('protected','fused'):
            base = ref['groups'][name][k]
            require(all(v==base[key] for key,v in g[name][k].items() if key in base),'Control counts')
            a = frozen['activity'][k]
            require(all(a[key]==v for key,v in ref['activity'][k].items() if key in a),'Control display')
    for k,row in g['all'].items():
        for parts in ([g['first'],g['same']],[g['single'],g['multiple']],doc['routes']):
            for key,v in row.items():
                if not key.endswith('_m'):
                    require(sum(p[k][key] for p in parts)==v,'Partition mismatch')
        require(g['beyond5'][k]['references']+g['within5'][k]['references']==605 and
                g['floor_miss'][k]['references']==22 and g['first'][k]['references']==39,'Diagnostic sets')
    require(set(doc['paired'])=={a+'_'+b for a,b in PAIRS},'Paired comparisons')
    for a,b in PAIRS:
        validate_pair(g['all'][a],g['all'][b],doc['paired'][a+'_'+b])


def main():
    rows = replay.prepare()
    before = source()
    groups,routes,paired = grade(rows)
    doc = dict(source=before,groups=groups,routes=routes,paired=paired)
    verify(doc)
    prior.save(OUTPUT,doc)
    stats = json.loads(replay.FREEZE.read_text('utf8'))['activity']
    for k,v in groups['all'].items():
        print(k,v,groups['first'][k]['pass5'],stats[k],flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
