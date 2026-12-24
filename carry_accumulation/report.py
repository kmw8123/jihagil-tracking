"""Anonymous counts and cross-checks against the previous 75/43 development studies."""
from pathlib import Path
import json

import numpy as np
from carry_cap.records import require
from carry_heading.training import CLOCKS
from carry_heading.experiment import OUTPUT as ORIGINAL,verify as verify_original
from .checkpoints import PERIODS,POLICIES

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'aggregate.json'
DIAGNOSTIC = HERE/'diagnostic.json'
BASE = ('still','raw','corrected','zero','magnetic')
BANDS = ((0,15),(15,30),(30,60),(60,120),(120,None))


def source():
    names = ('PLAN.md sensors.py checkpoints.py report.py experiment.py '
             '../carry_heading/training.py ../carry_heading/experiment.py ../carry_heading/model.py '
             '../carry_heading/weights.json ../carry_heading/aggregate.json '
             '../carry_vector/metrics.json ../carry_cap/records.py ../magnetic_carry/study.py '
             '../axis_carry/drift.py ../axis_carry/study.py ../tracking/motion.py').split()
    # The existing helper resolves paths from carry_heading, so use this directory directly.
    from hashlib import sha256
    return {key:sha256((HERE/key).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for key in names}


def stats(d):
    require(len(d)>0 and np.isfinite(d).all() and (d>=0.).all(),'Non-finite error')
    return dict(mae=round(float(d.mean()),5),p90=round(float(np.percentile(d,90)),5),
                pass3=int((d<=3.).sum()),pass5=int((d<=5.).sum()))


def compare(d,old):
    require(d.shape==old.shape and np.isfinite(old).all(),'Unpaired baseline')
    values = stats(d)
    for k in (3,5):
        values['gain'+str(k)] = int(((d<=k)&(old>k)).sum())
        values['loss'+str(k)] = int(((d>k)&(old<=k)).sum())
    return values


def group_clock(rows,hz):
    names = rows[0]['errors'].keys()
    require(all(r['errors'].keys()==names for r in rows),'Unmatched methods')
    times = np.concatenate([np.arange(1,len(r['valid'])+1)/hz for r in rows])
    valid = np.concatenate([r['valid'] for r in rows])
    errors = {name:np.concatenate([r['errors'][name] for r in rows])[valid] for name in names}
    old = errors['corrected']
    methods = {name:compare(d,old) for name,d in errors.items()}
    elapsed = {}
    for left,right in BANDS:
        subset = (times>left)&(times<=(np.inf if right is None else right))
        keep = subset[valid]
        if not keep.any():
            continue
        records = sum(int(r['valid'][left*hz:None if right is None else right*hz].any()) for r in rows)
        elapsed[str(left)] = dict(n=int(keep.sum()),records=records,
                                  scores={k:stats(d[keep]) for k,d in errors.items()})
    periods = {}
    for period in map(str,PERIODS):
        modes = {}
        for policy in POLICIES:
            entries = [r['simulation'][period][policy] for r in rows]
            d = np.concatenate([x for x,_ in entries])[valid]
            counts = {key:sum(n[key] for _,n in entries) for key in entries[0][1]}
            modes[policy] = dict(compare(d,old),**counts)
        periods[period] = modes
    common = dict(n=len(old),excluded=int((~valid).sum()))
    return dict(**common,scores=methods,elapsed=elapsed),dict(**common,baseline=stats(old),periods=periods)


def aggregate(walks):
    groups,privileged = {},{}
    for ds,modes in walks.items():
        groups[ds],privileged[ds] = {},{}
        for mode,records in modes.items():
            quiet = [r['quiet'] for r in records]
            group = dict(records=len(records),quiet_seconds=sum(quiet),quiet_records=sum(n>0 for n in quiet))
            diag = dict(records=len(records))
            for name,hz in zip(CLOCKS,(1,2),strict=True):
                group[name],diag[name] = group_clock([r[name] for r in records],hz)
            groups[ds][mode],privileged[ds][mode] = group,diag
    return groups,privileged


def mean(nscore):
    n = np.array([a for a,_ in nscore])
    values = [v for _,v in nscore]
    def avg(q):
        return round(float(np.mean(q)),5)
    return dict(conditions=len(n),mae=avg([x['mae'] for x in values]),
                pct3=avg(100*np.array([x['pass3'] for x in values])/n),
                pct5=avg(100*np.array([x['pass5'] for x in values])/n))


def macro(groups,privileged=False):
    results = {}
    for name in CLOCKS:
        rows = [r[name] for modes in groups.values() for r in modes.values()]
        if privileged:
            scores = {'none':mean([(r['n'],r['baseline']) for r in rows])}
            for period in map(str,PERIODS):
                scores[period] = {p:mean([(r['n'],r['periods'][period][p]) for r in rows])
                                  for p in POLICIES}
        else:
            scores = {p:mean([(r['n'],r['scores'][p]) for r in rows]) for p in BASE}
        results[name] = scores
    return results


def counts_ok(x,n,ref=None):
    require(0<=x['pass3']<=x['pass5']<=n and x['mae']>=0. and x['p90']>=0.,'Bad counts')
    if ref is None:
        return
    for k in ('3','5'):
        old = ref['pass'+k]
        gain,loss = x['gain'+k],x['loss'+k]
        require(0<=loss<=old and 0<=gain<=n-old and x['pass'+k]==old+gain-loss,'Unpaired counts')


def verify(main,diag):
    prior = json.loads(ORIGINAL.read_text('utf8'))
    verify_original(prior)
    control = json.loads((HERE.parent/'carry_vector/metrics.json').read_text('utf8'))['development']
    require(main['source']==diag['source']==source() and
            main['postlaunch_truth'] is False and diag['postlaunch_truth'] is True,
            'Source or access regime changed')
    require(main['groups'].keys()==diag['groups'].keys()==prior['groups'].keys()
            and main['people']==prior['people'],'Missing dataset')
    for ds,modes in main['groups'].items():
        require(modes.keys()==diag['groups'][ds].keys()==prior['groups'][ds].keys(),'Missing mode')
        for mode,g in modes.items():
            d = diag['groups'][ds][mode]
            old = prior['groups'][ds][mode]
            require(0<=g['quiet_records']<=g['records']==old['records']==d['records'],'Record counts')
            for name in CLOCKS:
                r,q = g[name],d[name]
                n = r['n']
                windows = old[name]['windows']['1']
                require(n==q['n'] and r['excluded']==q['excluded'] and
                        n+r['excluded']==windows['n']+windows['excluded'] and n>=windows['n']
                        and sum(b['n'] for b in r['elapsed'].values())==n,'Optical coverage')
                ref = r['scores']['corrected']
                require(all(ref[k]==v for k,v in q['baseline'].items()),'Diagnostic reference changed')
                expected = set(BASE)
                if ds=='Tyrex':
                    require(r['scores']['magnetic']==ref,'Missing magnetometer must fall back')
                    if name=='whole':
                        expected.update(('prior','prior_adjusted'))
                        before = control[mode.split('_')[0]]['cumulative']
                        require(n==before['n'] and r['excluded']==before['excluded'],'Old coverage')
                        for method,arm in [('prior','speed'),('still','still')]:
                            require(all(r['scores'][method][k]==v for k,v in before['position_m'][arm].items()),
                                    'Original cumulative control changed')
                require(set(r['scores'])==expected,'Unknown method')
                for method,v in r['scores'].items():
                    counts_ok(v,n,ref)
                    for key in ('pass3','pass5'):
                        require(sum(b['scores'][method][key] for b in r['elapsed'].values())==v[key],
                                'Elapsed mismatch')
                require(set(q['periods'])==set(map(str,PERIODS)),'Reference period mismatch')
                for policies in q['periods'].values():
                    require(set(policies)==set(POLICIES),'Missing diagnostic')
                    for method,v in policies.items():
                        counts_ok(v,n,ref)
                        require(0<=v['positions']<=v['scheduled'] and 0<=v['bearings']<=v['scheduled']
                                and (method!='heading' or v['positions']==0)
                                and (method!='position' or v['bearings']==0),'Invalid anchors')
    require(main['macro']==macro(main['groups']) and diag['macro']==macro(diag['groups'],True),
            'Changed macro averages')
