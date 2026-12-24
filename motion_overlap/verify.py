"""Reconcile public counts and source fingerprints without opening sensor files."""
from . import read,require
from .audit import config,signature
from .challenge import EXPECTED,SEEDS,hashes
from .control import code
from .scope import SIZES,SPLITS
from .search import CHANNELS


def validate(report,synthetic,control):
    require(report['source']==signature() and synthetic['source']==hashes(),'Outdated audit code')
    require(report['config']==config(),'Detector settings changed')
    require(report['partitions_by_site']=={k:list(v) for k,v in SIZES.items()},'Unexpected sites')
    sizes={role:sum(row[i] for row in SIZES.values()) for i,role in enumerate(SPLITS)}
    require(report['partitions']==sizes,'Partition sizes changed')
    total=sum(sizes.values())
    pairs=total*(total-1)//2
    coverage=report['search']
    require(set(coverage)==set(CHANNELS),'Missing channel')
    for v in coverage.values():
        require(v['with_anchors']==total and 0<v['anchors']<=v['samples'] and
                0<v['searched']<=v['samples'] and
                0<=v['candidate_pairs']<=v['lag_candidates']<=v['anchor_hits']//2,
                'Bad coverage or search counts')
    results=report['results']
    require(set(results)=={'train_train','train_validation','validation_validation'},
            'Unexpected comparisons')
    for name,row in results.items():
        a,b=name.split('_')
        n=sizes[a]*(sizes[a]-1)//2 if a==b else sizes[a]*sizes[b]
        require(all(type(v) is int and v>=0 for v in row.values()),'Invalid count')
        tags=('exact','approximate','independent','acceleration_only','gyroscope_only')
        require(row['pairs']==n and sum(row[k] for k in tags)==row['review']
                <=row['candidates']<=n,'Bad pair or detection counts')
    candidates=sum(row['candidates'] for row in results.values())
    bounds=[v['candidate_pairs'] for v in coverage.values()]
    require(max(bounds)<=candidates<=sum(bounds),'Invalid candidate union')
    require(sum(v['pairs'] for v in results.values())==pairs,'Missing comparisons')
    require(sum(v['review'] for v in results.values())==report['review'],'Invalid review count')
    n=len(SEEDS)*len(EXPECTED)
    require(synthetic['trials']==synthetic['correct']==n and
            synthetic['cases']=={k:dict(expected=v,trials=len(SEEDS),correct=len(SEEDS))
                                   for k,v in EXPECTED.items()},'Snapshot mismatch')
    require(control['source']==code(),'Positive control code changed')
    checks=control['control']
    require(set(checks)==set(SPLITS),'Incomplete controls')
    for role,v in checks.items():
        require(v['records']==sizes[role] and v['exact']>=0 and v['other']>=0 and
                v['exact']+v['other']==v['eligible']<=v['records'],'Bad positive control counts')
    return dict(pairs=pairs,review=report['review'],synthetic=n,
                detected_controls=sum(v['exact'] for v in checks.values()))


if __name__=='__main__':
    print(validate(read('results'),read('synthetic'),read('control')))
