"""Post-hoc temporal alignment. Only this module reads the full reference."""

from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from lift_inertial import review, run
from lift_inertial.signals import require
from perfloc_source.height import spans
from perfloc_track import marks
from vertical_feed import study

HERE = Path(__file__).resolve().parent


def distribution(v):
    if not len(v):
        return dict(n=0, medianMs=None, p95Ms=None)
    d = np.array(v)*1000.
    return dict(n=len(v), medianMs=round(float(np.median(d)),2),
                p95Ms=round(float(np.percentile(d,95)),2))


def counts():
    return Counter(total=0,right=0,wrong=0,missing=0,oppositeEver=0,rightEver=0,up=0,
                   upRight=0,down=0,downRight=0,carry=0,recent=0,unrelated=0,
                   previousDirection=0,previousAvailable=0,continuedOpposite=0,
                   recovered=0,unrecovered=0,steady=0,sameHeightMissing=0,
                   followsWrong=0,followsRight=0,ended=0,unended=0)


def investigate(s, ref, t, y, base, lo, hi, start, target, previous, row, durations):
    indices = np.flatnonzero(s[lo:hi]) + lo
    right = indices[s[indices] == target]
    wrong = indices[s[indices] == -target]
    row.update(total=1,up=int(target>0),down=int(target<0),
               oppositeEver=int(len(wrong)>0), rightEver=int(len(right)>0))
    if not len(indices):
        row['missing'] += 1
        return 'missing', None
    first = indices[0]
    if s[first] == target:
        row.update(right=1,upRight=int(target>0),downRight=int(target<0))
        durations['rightFirst'].append(t[first]-start)
        return 'right', t[first]
    row['wrong'] += 1
    durations['wrongFirst'].append(t[first]-start)
    if previous:
        row.update(previousAvailable=1, previousDirection=int(s[first] == previous))
    carry = lo > 0 and first == lo and s[lo-1] == s[first]
    cross = np.flatnonzero(s[:lo])
    recent = bool(len(cross) and s[cross[-1]] == s[first] and t[first]-t[cross[-1]] <= 2)
    row['carry' if carry else 'recent' if recent else 'unrelated'] += 1
    if ref is not None:
        row['continuedOpposite'] += int(first > 0 and ref[first-1] == s[first])
    if lo > 0 and base[lo-1] == base[first] and np.isfinite(y[[lo-1, first]]).all():
        delta = (y[first]-y[lo-1])*target
        row['steady' if abs(delta)<=.4 else 'followsRight' if delta>0 else 'followsWrong'] += 1
    else:
        row['sameHeightMissing'] += 1
    end = first + 1
    while end < hi and s[end] == s[first]:
        end += 1
    if end < hi:
        row['ended'] += 1
        durations['endOfWrongRun'].append(t[end]-t[first])
    else:
        row['unended'] += 1
    if len(right):
        row['recovered'] += 1
        durations['firstCorrectAfterWrong'].append(t[right[0]]-t[first])
    else:
        row['unrecovered'] += 1
    return 'wrong', t[first]


def summary(records, orig, changed):
    metrics = [counts(),counts()]
    timing = [defaultdict(list),defaultdict(list)]
    whole = [Counter(ticks=0,sameAsLastTick=0,repeatWithinTwo=0,flatIntervals=0,
                     flatSignalled=0,flatTicks=0) for _ in range(2)]
    table = Counter()
    diff = []
    for entry in records:
        t,y,base = [entry[k] for k in ('t','y','base')]
        elapsed, elevation = entry['marks']
        limits = np.searchsorted(t, elapsed, side='right')
        a, b = spans(elevation)
        source = [entry[orig],entry[changed]]
        for total, series in zip(whole,source,strict=True):
            events = np.flatnonzero(series)
            total['ticks'] += len(events)
            total['sameAsLastTick'] += int(np.count_nonzero((series[1:] == series[:-1]) & (series[1:] != 0)))
            total['repeatWithinTwo'] += int(np.count_nonzero(
                (np.diff(t[events])<=2)&(np.diff(series[events])==0)))
            for i in np.flatnonzero(np.diff(elevation) == 0):
                n = int(np.count_nonzero(series[limits[i]:limits[i+1]]))
                total.update(flatIntervals=1,flatSignalled=int(n>0),flatTicks=n)
        previous = 0
        for i, j in zip(a,b,strict=True):
            d = int(np.sign(elevation[j]-elevation[i]))
            pair = [investigate(s,source[0],t,y,base,limits[i],limits[j],elapsed[i],d,previous,
                                metrics[k],timing[k]) for k,s in enumerate(source)]
            (before,u),(after,v) = pair
            table[before+'_'+after] += 1
            if before == after == 'right':
                diff.append(v-u)
            previous = d
    output = dict(pairs=dict(table),deltaFirstCommonRight=distribution(diff))
    for k, name in enumerate(('previous','candidate')):
        s = metrics[k]
        require(s['total'] == s['right']+s['wrong']+s['missing'] == sum(table.values()),'Coverage')
        require(s['wrong'] == s['carry']+s['recent']+s['unrelated'] == s['ended']+s['unended']
                == s['recovered']+s['unrecovered'] == s['steady']+s['followsRight']+
                   s['followsWrong']+s['sameHeightMissing'],'Wrong partition')
        output[name] = dict(interval=s, continuous=whole[k], timing={
            t:distribution(timing[k][t]) for t in ('rightFirst','wrongFirst','endOfWrongRun',
                                                    'firstCorrectAfterWrong')})
    return output


def report(raw,new,seal):
    require(seal == review.read(HERE/'lock.json'), 'Unsealed')
    baseline = review.read(study.HERE/'report.json')['results']
    outputs = {}
    for task in study.TASKS:
        records = []
        for unit in study.raw.DEVICES:
            frames = raw[task,unit]
            labels = marks.labels(task,unit)
            require(study.assess(frames,labels)==baseline[task][unit], 'Changed reference score')
            t, base, y, direction = [np.array([r[i] for r in frames],float)
                                     for i in range(4)]
            require(all(len(r[4])<=1 for r in frames), 'Multiple old events')
            lift = np.array([r[4][0] if r[4] else 0 for r in frames])
            onset, active, lift_onset = np.array(new[task,unit]).T
            elapsed = (np.rint(labels[:,0]*1000)-round(labels[0,0]*1000))/1000.
            records.append(dict(t=t,y=y,base=base,pressure=direction,lift=lift,onset=onset,
                                active=active,liftOnset=lift_onset,marks=(elapsed,labels[:,3])))
        item = {k:summary(records,k,v) for k,v in [('pressure','onset'),('lift','liftOnset')]}
        item['activeTicks'] = sum(int(np.count_nonzero(r['active'])) for r in records)
        outputs[task] = item
    result = dict(lock=review.stamp(HERE/'lock.json'),score=review.stamp(HERE/'measure.py'),
                  results=outputs, deployed=False, fieldVerified=False, reusedDevelopment=True,
                  independentTest=False)
    run.save(HERE/'report.json',result)
    for k in study.TASKS:
        for mode in ['pressure','lift']:
            r = outputs[k][mode]
            print(k,mode,r['pairs'])
