"""Train and development cross-record audit. No source identifiers are published."""
from . import digest,HERE,publish,require
from .scope import source,SIZES,SPLITS
from .search import CHANNELS,candidates,checked,STRIDE,LAGS,TOL,SPAN,CLOCK,EXACT_TIME,SWING
from .windows import confirm,SECONDS,UNIQUE,MAX_GAP,RMS,MOVING


def signature():
    return {'motion_overlap/'+name:digest(HERE/name)
            for name in ('__init__.py','scope.py','search.py','windows.py','audit.py')}


def config():
    return dict(seconds=SECONDS,step=1,unique_per_bin=UNIQUE,max_gap_s=MAX_GAP,
                rms=RMS,active_bins=MOVING,tolerance_xyz=TOL,clock_tolerance_s=CLOCK,
                exact_spread_s=EXACT_TIME,anchor_stride=STRIDE,anchor_indices=LAGS.tolist(),
                anchor_swing=SWING,anchor_separation_s=SPAN)


def run(groups,progress=None):
    require(set(groups)==set(SPLITS),'Only train and validation accepted')
    roles=[s for s in SPLITS for _ in groups[s]]
    get=checked([r for s in SPLITS for r in groups[s]])
    count=len(roles)
    results={}
    for i,left in enumerate(SPLITS):
        for right in SPLITS[i:]:
            n,m=len(groups[left]),len(groups[right])
            size=n*(n-1)//2 if left==right else n*m
            results[left+'_'+right]=dict(pairs=size,candidates=0,exact=0,approximate=0,
                acceleration_only=0,gyroscope_only=0,independent=0,review=0)
    logs={}
    found={}
    for key in CHANNELS:
        if progress:
            progress(key,'start')
        pairs,logs[key]=candidates(get,count,key,progress)
        for pair,lags in pairs.items():
            i,j=pair
            a={k:get(i,k) for k in CHANNELS}
            b={k:get(j,k) for k in CHANNELS}
            single,joint=confirm(a,b,key,lags)
            info=found.setdefault(pair,dict(ACCE=False,GYRO=False,joint=0))
            info[key]=single
            info['joint']=max(info['joint'],joint)
        if progress:
            progress(key,logs[key])
    for (i,j),info in found.items():
        row=results[roles[i]+'_'+roles[j]]
        row['candidates']+=1
        if info['joint']:
            finding='exact' if info['joint']==2 else 'approximate'
        elif info['ACCE'] and info['GYRO']:
            finding='independent'
        elif info['ACCE'] or info['GYRO']:
            finding='acceleration_only' if info['ACCE'] else 'gyroscope_only'
        else:
            continue
        row[finding]+=1
        row['review']+=1
    return {'source':signature(),'config':config(),'partitions':{k:len(groups[k]) for k in SPLITS},
            'search':logs,'results':results,'review':sum(v['review'] for v in results.values())}


def main():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        before=signature()
        report=run(source(),print)
        require(report['source']==before,'Source changed during audit')
        report['partitions_by_site']={k:list(v) for k,v in SIZES.items()}
        print(report['results'])
        publish('results',report)
        if report['review']:
            raise SystemExit('Possible overlap, review before continuing')


if __name__=='__main__':
    main()
