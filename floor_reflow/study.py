"""Paired comparison at real marks only, after freezing all nine development walks."""
from collections import defaultdict, Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from paired.score import evaluate
from .replay import rows, ARMS, site, check, read

HERE = Path(__file__).resolve().parent
OUT = HERE/'aggregate.json'
PAIRS = [('original','pressure'),('pressure','trace')]
for key in ('pressure','trace'):
    PAIRS.extend([(key,key+'_graph'),(key,key+'_features'),(key+'_graph',key+'_features')])
PAIRS += [('original','pressure_features'),('pressure_features','trace_features')]


def source():
    names = ('PLAN.md __init__.py replay.py study.py ../level_trace/model.py ../level_trace/study.py '
             '../level_trace/aggregate.json ../survey_reverse/cross.py ../survey_reverse/cross-external.json '
             '../survey_reverse/fusion.py ../survey_reverse/replay.py ../survey_reverse/train.py '
             '../survey_reverse/fit-external.json ../survey_reverse/freeze-external.json '
             '../walk_graph/filter.py ../walk_graph/predict.py ../walk_graph/learn.py '
             '../walk_graph/stream-external.json ../moving_grid/generate.py ../moving_grid/external.json '
             '../motion_radius/learn.py ../station_radius/network.py ../signal_sequence/history.py '
             '../altitude_transfer/pressure.py ../altitude_transfer/study.py ../altitude_transfer/aggregate.json '
             '../route_transfer/site17.py ../tracking/evaluate.py ../paired/score.py')
    return {n:sha256((HERE/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in names.split()}


def summary(errors,mask):
    hits,details,trade = {},{},{}
    for arm in ARMS:
        e = errors[arm]
        check(e.shape==(len(mask),3) and mask.dtype==bool and not np.isnan(e).any() and
              (e[:,0]>=0).all() and np.isin(e[:,1:],[0,1]).all(),'Invalid scores')
        before = errors['original']
        np.testing.assert_array_equal(np.isfinite(e[:,0]),np.isfinite(before[:,0]))
        np.testing.assert_array_equal(e[:,2],before[:,2])
        if '_' in arm:
            np.testing.assert_array_equal(e[:,1],errors[arm.split('_')[0]][:,1])
        else:
            np.testing.assert_array_equal(e[:,0],before[:,0])
        d,f,_ = e[mask].T
        f = f.astype(bool)
        check(not (f & ~np.isfinite(d)).any(),'Missing point cannot hit')
        hits[arm] = dict(floor=f,joint3=f & (d<=3),joint5=f & (d<=5),horizontal5=d<=5)
        details[arm] = {k:int(q.sum()) for k,q in hits[arm].items()}
    for a,b in PAIRS:
        trade[a+'--'+b] = {}
        for k in ('joint3','joint5'):
            x,y = hits[a][k],hits[b][k]
            trade[a+'--'+b][k] = dict(gain=int((~x&y).sum()),loss=int((x&~y).sum()))
    return dict(n=int(mask.sum()),missing=int((~np.isfinite(d)).sum()),scores=details,changes=trade)


def grade(locked):
    flags = defaultdict(list)
    errors = defaultdict(list)
    counts = Counter(walks=len(locked))
    expected = [(s,i) for s in site.SITES for i in range(len(site.codes(s,'validation')))]
    check([(s,i) for s,i,_ in locked]==expected,'Development records')
    for s,i,d in locked:
        name = site.codes(s,'validation')[i]
        with np.load(site.release.SITE/'validation'/(name+'.npz'),allow_pickle=False) as f:
            y = f['POSI']
        counts.update(ticks=len(d['t']),missing=int((~np.isfinite(d['trace'][:,2])).sum()))
        for arm in ARMS:
            errors[arm].append(evaluate(d['t'],d[arm],y,d['origin']))
        for x,z in [('original','pressure'),('pressure','trace')]:
            diff = np.isfinite(d[x][:,2])&(d[x][:,2]!=d[z][:,2])
            counts[z+'_edited'] += int(diff.sum())
            counts[z+'_walks'] += int(diff.any())
        change = np.diff(y[:,3])!=0
        p = np.full(len(change),d['has_pressure'],bool)
        weak = ~p & (s=='UJIUB')
        for key,sel in [('all',np.ones(len(change),bool)),('pressure',p),('absent',~p),
                        ('change',change),('same',~change),('eligible',weak),
                        ('eligible_change',weak&change),('eligible_same',weak&~change),
                        ('pressure_change',p&change),('pressure_same',p&~change)]:
            flags[key].append(sel)
        for k in site.SITES:
            flags[k].append(np.full(len(change),k==s,bool))
    errors = {k:np.vstack(x) for k,x in errors.items()}
    return dict(counts=dict(counts),groups={k:summary(errors,np.concatenate(v)) for k,v in flags.items()})


def verify(doc):
    check(doc['source']==source(),'Changed implementation')
    counts = doc['counts']
    check([counts[k] for k in ('walks','ticks','missing','trace_edited','trace_walks')]==
          [9,14739,13,495,2],'Changed input coverage')
    groups = doc['groups']
    a = groups['all']
    check(a['n']==607 and a['missing']==2 and groups['change']['n']==39
          and groups['pressure_change']['n']==22 and groups['eligible']['n']==164,'Denominator')
    locked = read('../survey_reverse/cross-external')['groups']
    for name,key in [('original','original'),('pressure','altitude')]:
        ref = locked[key]['groups']['all']['damp']
        check(a['scores'][name]==dict(floor=ref['floor'],joint3=ref['pass3'],joint5=ref['pass5'],
              horizontal5=ref['horizontal5']),'Changed prior')
    for k,ref in read('../level_trace/aggregate')['groups'].items():
        for metric in ('floor','joint3','joint5'):
            target = ref['trace'][metric]
            score = groups[k]['scores']
            check((score['trace'][metric],score['pressure'][metric])==(target['new'],target['old']),
                  'Changed trace control')
            if metric!='floor':
                check(groups[k]['changes']['pressure--trace'][metric]==
                      dict(gain=target['gain'],loss=target['loss']),'Changed trace pairs')
    for g in groups.values():
        check(set(g['scores'])==set(ARMS) and len(g['changes'])==len(PAIRS),'Methods')
        for arm,v in g['scores'].items():
            check(0<=v['joint3']<=v['joint5']<=min(v['floor'],v['horizontal5']) and
                  max(v['floor'],v['horizontal5'])<=g['n']-g['missing'] and
                  v['floor']==g['scores'][arm.split('_')[0]]['floor'],'Impossible scores')
        for left,right in PAIRS:
            for metric,net in g['changes'][left+'--'+right].items():
                old,new = [g['scores'][a][metric] for a in (left,right)]
                check(old+net['gain']==new+net['loss'] and 0<=net['gain']<=g['n']-g['missing']-old
                      and 0<=net['loss']<=old,'Invalid pair')
    def flat(tree):
        if isinstance(tree,dict):
            for key in sorted(tree):
                yield from flat(tree[key])
        else:
            yield tree
    for whole,parts in [('all',site.SITES),('all',('pressure','absent')),('all',('change','same')),
                         ('pressure',('pressure_change','pressure_same')),
                         ('eligible',('eligible_change','eligible_same'))]:
        total = np.array(list(flat(groups[whole])))
        np.testing.assert_array_equal(total,sum(np.array(list(flat(groups[p]))) for p in parts))


def main():
    src = source()
    locked = list(rows())
    doc = dict(source=src,**grade(locked))
    verify(doc)
    if OUT.exists():
        check(json.loads(OUT.read_text('utf8'))==doc,'Changed aggregate')
    else:
        with OUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')
    print(doc['counts'],doc['groups']['all'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
