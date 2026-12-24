"""Private annotations are for stratification only. All outputs are aggregate counts."""
from bisect import bisect_right
from collections import Counter, defaultdict

import numpy as np

from recorder.recording import VOCAB
from tracking.evaluate import evaluate
from tracking.train import xy
from . import check

FACILITIES = ('stairs','escalator','elevator')
CORE = ('hand/walk','pocket/walk','hand/run','pocket/run')
CUT = ('upto3','over3_to5','over5')
CONTEXT = ('change','next_same','other_same')


def tags(labels,modes):
    """Left-closed intervals. A selection exactly at arrival starts the next leg."""
    check(len(labels)>=2 and modes and modes[0][0]==0,'최초 상태나 기준점이 없습니다.')
    check(all(a[0]<b[0] for data in (modes,labels) for a,b in zip(data,data[1:])),
          '기준점과 상태 시각이 중복되거나 역전됐습니다.')
    check(all(row[0]>=0 and row[2] in VOCAB['kind'] for row in labels) and
          all(r[1] in VOCAB['carry'] and r[2] in VOCAB['motion'] for r in modes),'알 수 없는 수동 분류입니다.')
    states = [m for i,m in enumerate(modes) if not i or m[1:]!=modes[i-1][1:]]
    clock = [m[0] for m in states]
    out = []
    for a,b in zip(labels,labels[1:]):
        first = bisect_right(clock,a[0])-1
        last = bisect_right(clock,b[0])-1
        switched = first!=last and clock[first+1]<b[0]
        mode = 'mixed' if switched else '/'.join(states[first][1:])
        pair = a[2]=='connector_entry' and b[2]=='landing'
        edge = a[2]=='connector_entry' or b[2]=='landing'
        kind = 'pair' if pair else 'unpaired' if edge else 'other'
        out.append((mode,kind,last!=first))
    return out


def geometry(ref,origin):
    check(ref.ndim==2 and ref.shape[1]==4 and len(ref)>=2 and np.isfinite(ref).all() and
          np.isfinite(origin).all() and np.all(np.diff(ref[:,0])>0) and
          np.array_equal(ref[:,3],np.rint(ref[:,3])),'기준점 시각 또는 층 정보 오류입니다.')
    z = xy(ref,np.asarray(origin,float))
    delta = np.linalg.norm(np.diff(z,axis=0),axis=1)
    radial = np.linalg.norm(z[1:]-z[0],axis=1)
    change = np.diff(ref[:,3])!=0
    after = np.r_[False,change[:-1]] & ~change
    context = np.where(change,'change',np.where(after,'next_same','other_same'))
    return delta,radial,context


def plan(ref,origin,n):
    delta,radial,context = geometry(ref,origin)
    levels = Counter(str(int(f)) for f in ref[1:,3])
    return dict(sessions=n,marks=n*len(delta),adjacent_over5=n*int((delta>5).sum()),
                arrivals_by_floor={k:n*v for k,v in sorted(levels.items())},
                chord_sum_m=int(round(n*float(delta.sum()))) if n*len(delta)>=3 else None,
                origin_over5=n*int((radial>5).sum()),change=n*int((context=='change').sum()),
                next_same=n*int((context=='next_same').sum()),
                start_pass5=n*int(((radial<=5)&(ref[1:,3]==ref[0,3])).sum()))


def metric(error,baseline):
    live = np.isfinite(error[0])
    same = live and bool(error[1])
    result = Counter(n=1,missing=int(not live),wrong_floor=int(live and not same),
                     horizontal_miss=int(same and error[0]>5))
    for k in (3,5):
        good = same and error[0]<=k
        fixed = bool(baseline[1]) and baseline[0]<=k
        result['pass'+str(k)] = int(good)
        result['hold'+str(k)] = int(fixed)
        result['gain'+str(k)] = int(good and not fixed)
        result['loss'+str(k)] = int(fixed and not good)
    return result


def band(distance):
    return CUT[int(distance>3)+int(distance>5)]


def facility(mode,kind,context):
    if kind=='unknown':
        return 'unknown'
    motion = mode.split('/')[-1]
    if kind=='pair':
        if context!='change':
            return 'pair_same_floor'
        return motion if motion in FACILITIES else 'pair_uncertain'
    if kind=='unpaired':
        return 'unpaired'
    if context=='change' or motion in FACILITIES:
        return 'unpaired'
    return 'other'


class Book:
    def __init__(self):
        self.all = Counter()
        self.data = defaultdict(lambda:defaultdict(Counter))
        self.chord = Counter()
        self.diagnostics = Counter(sessions=0,endpoint_disagrees=0)

    def add(self,t,path,ref,origin,annotations=None):
        delta,radial,context = geometry(ref,origin)
        check(t.ndim==1 and len(t) and np.isfinite(t).all() and np.all(np.diff(t)>0)
              and path.shape==(len(t),3) and not np.isinf(path).any(),'추정 시각 또는 위치 형식 오류입니다.')
        if annotations is None:
            annotations = [('unknown','unknown',False)]*len(delta)
        check(len(delta)==len(annotations),'상태 구간 수와 표식 수가 다릅니다.')
        e = evaluate(t,path,ref,origin)
        stay = np.tile(np.r_[xy(ref[:1],origin)[0],ref[0,3]],(len(delta),1))
        b = evaluate(ref[1:,0],stay,ref,origin)
        self.diagnostics['sessions']+=1
        for j,(mode,kind,changed) in enumerate(annotations):
            check(mode in ('unknown','mixed') or mode in
                  {c+'/'+m for c in VOCAB['carry'] for m in VOCAB['motion']},'잘못된 휴대 상태입니다.')
            self.diagnostics['endpoint_disagrees']+=int(changed)
            self.chord[mode] += float(delta[j])
            stats = metric(e[j],b[j])
            self.all.update(stats)
            groups = dict(mode=mode,floor=str(int(ref[j+1,3])),adjacent=band(delta[j]),origin=band(radial[j]),
                          context=str(context[j]),facility=facility(mode,kind,context[j]))
            if delta[j]>5:
                groups['mode_over5'] = mode
            if radial[j]>5:
                groups['mode_origin_over5'] = mode
            if context[j]=='change':
                groups['mode_change'] = mode
            for group,key in groups.items():
                self.data[group][key].update(stats)

    def finish(self):
        result = {}
        for group in ('mode','mode_over5','mode_origin_over5','mode_change','floor','adjacent',
                      'origin','context','facility'):
            # Zero rows show what is missing in the proposed campaign.
            fill = CORE if group.startswith('mode') else CUT if group in ('adjacent','origin') else (
                CONTEXT if group=='context' else FACILITIES if group=='facility' else ())
            for key in fill:
                self.data[group][key].update({})
            result[group] = {k:{name:row[name] for name in self.all}
                             for k,row in sorted(self.data[group].items())}
        chord = {k:int(round(self.chord[k])) if v['n']>=3 else None for k,v in result['mode'].items()}
        doc = dict(all=dict(self.all),groups=result,chord_sum_m_by_mode=chord,**dict(self.diagnostics))
        verify(doc)
        return doc


def verify(doc):
    rows = doc['groups']
    check(set(rows['mode'])==set(doc['chord_sum_m_by_mode']) and all(
          (type(d) is int and d>=0) if rows['mode'][m]['n']>=3 else d is None
          for m,d in doc['chord_sum_m_by_mode'].items()),'거리 집계 오류입니다.')
    matched = dict(mode_over5=rows['adjacent']['over5'],mode_origin_over5=rows['origin']['over5'],
                   mode_change=rows['context']['change'])
    check(doc['sessions']>0 and 0<=doc['endpoint_disagrees']<=doc['all']['n'],'기록 개수 오류입니다.')
    for name,group in rows.items():
        expected = matched.get(name,doc['all'])
        for key,v in expected.items():
            check(sum(x[key] for x in group.values())==v,'하위 집계 합계가 다릅니다.')
        for a in group.values():
            n = a['n']
            check(all(type(x) is int and x>=0 for x in a.values()) and
                  a['missing']+a['wrong_floor']+a['horizontal_miss']+a['pass5']==n and
                  a['pass3']<=a['pass5'] and a['hold3']<=a['hold5']<=n,'실패 유형 합계 오류입니다.')
            for r in ('3','5'):
                hold = a['hold'+r]
                check(a['pass'+r]+a['loss'+r]==hold+a['gain'+r] and
                      a['loss'+r]<=hold and a['gain'+r]<=n-hold,'출발 고정 대조 합계 오류입니다.')
