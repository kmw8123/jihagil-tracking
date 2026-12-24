"""Freeze all 15 screens before accessing development reference markers."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from lookahead_audit import audit as earlier
from .core import check, count, candidates, summary, MODES, K

HERE = Path(__file__).resolve().parent
OUT = HERE/'aggregate.json'


def version():
    keys = ('__init__.py PLAN.md core.py audit.py ../segment_motion/evaluation.py '
            '../segment_motion/prepare.py ../segment_motion/cache.py ../segment_motion/streams.json '
            '../segment_motion/input-phone.json ../segment_motion/input-external.json '
            '../segment_motion/results-research.json ../segment_motion/results-phone.json '
            '../segment_motion/results-external.json ../lookahead_audit/audit.py '
            '../lookahead_audit/aggregate.json ../drift_axes/aggregate.json ../drift_axes/audit.py '
            '../tracking/evaluate.py ../tracking/train.py ../paired/score.py ../route_transfer/evaluate.py')
    return {k:sha256((HERE/k).read_bytes()).hexdigest() for k in keys.split()}


def freeze(mode, src):
    check(mode in MODES,'Only existing development caches')
    records = {}
    expected = ('CAR','UJITI','UJIUB') if mode=='external' else ('2018','2019','2020','2022','2025')
    for s,i,a,_,prior,origin in src.inputs(mode):
        check(s in expected and (s,i) not in records,'Unexpected walk')
        t,v = a['t'],a['v']
        paths,valid = candidates(t,prior,v)
        n = len(t)//2
        small,early = candidates(t[:n],prior[:n],v[:n])
        np.testing.assert_array_equal(small,paths[:n])
        np.testing.assert_array_equal(early,valid[:n])
        records[s,i] = (t,origin,v,paths,valid)
    ticks = sum(len(w[0]) for w in records.values())
    check((len(records),ticks)==((9,14739) if mode=='external' else (63,56533)), 'Coverage')
    return records


def score(mode,records,src):
    # All operations here are retrospective. The old mark-timed comparison is
    # kept separate and can never enter the candidate matrix.
    from drift_axes.audit import components,xy
    matrices, masks, multi, timed = [],[],[],[]
    for key,(t,origin,v,paths,valid) in records.items():
        truth = src.ev.truth(*key)
        k = t.searchsorted(truth[1:,0],side='right')-1
        block = np.stack([src.ev.evaluate(t,path,truth,origin)
                          for path in paths.transpose(1,0,2)],axis=1)
        matrices.append(block)
        masks.append(valid[k] & (k[:,None]>=0) & np.isfinite(block[:,0,:1]))
        multi.extend([bool(block[:,0,2].any())]*len(k))
        if mode!='external':
            check((k>=0).all() and np.isfinite(block[:,0,0]).all(),'Clock')
            coords = xy(truth,origin)
            q = coords[:,0]+1j*coords[:,1]
            d = np.diff(np.r_[0j,np.cumsum(v)[k]])
            r = components(paths[k,0,0]+1j*paths[k,0,1],q,d)
            timed.extend(abs(r['carry'])<=5.)
    rows = np.vstack(matrices)
    check(src.ev.tables(rows[:,0])==src.read('results-'+mode)['scores']['previous'],'Baseline')
    return rows,np.vstack(masks),np.asarray(multi),np.asarray(timed)


def groups(mode,records,rows,usable,multi,timed):
    data = dict(walks=len(records),ticks=sum(len(x[0]) for x in records.values()),
                all=summary(rows,usable),multi=summary(rows[multi],usable[multi]),
                single=summary(rows[~multi],usable[~multi]))
    if mode=='external':
        return data
    import drift_axes
    old = drift_axes.read('aggregate')
    check(old['source']==drift_axes.source(),'Stale axis analysis')
    for key in ('all','multi','single'):
        row,ref = data[key],old['modes'][mode][key]
        check((row['n'],row['floor'],row['5']['previous'],row['5']['xy'])==
              (ref['n'],ref['floor'],ref['pass5'],ref['outside']['n']),'Different axis outcome')
    same = multi & (rows[:,0,1]==1)
    missed,ok = same & (rows[:,0,0]>5), same & (rows[:,0,0]<=5)
    here = (rows[:,1:,0]<=5).any(axis=1)
    risk = (rows[:,1:,0]>5).any(axis=1)
    ref = old['modes'][mode]['multi']
    check(count(missed&timed)==ref['carry_loss'] and count(ok&~timed)==ref['carry_gain'],
          'Different mark comparison')
    data['posthoc_multi_5'] = dict(prior_mark_recovers=count(missed&timed),
        recovered_by_both=count(missed&timed&here),prior_mark_only=count(missed&timed&~here),
        clock_only=count(missed&~timed&here),prior_mark_loses=count(ok&~timed),
        at_risk_both=count(ok&~timed&risk))
    return data


def main():
    from segment_motion import evaluation as src
    from threadpoolctl import threadpool_limits
    stamp = version()
    with threadpool_limits(limits=1):
        frozen={mode:freeze(mode,src) for mode in MODES}
        check(list(frozen['research'])==list(frozen['phone']),'Walk order')
        batches={mode:score(mode,frozen[mode],src) for mode in MODES}
        modes={mode:groups(mode,frozen[mode],*batches[mode]) for mode in MODES}
        rows={k:batches[k][0][:,:6] for k in earlier.MODES}
        valid={k:batches[k][1][:,:5] for k in earlier.MODES}
        prev=json.loads((earlier.HERE/'aggregate.json').read_text('utf8'))
        check(prev['source']==earlier.version() and
              earlier.diagnose(rows,valid,batches['research'][2],src)==prev['modes'],'Early windows')
        shared=batches['research'][2].copy()
        for k in earlier.MODES:
            shared &= (rows[k][:,0,1]==1)&(rows[k][:,0,0]>5)
        check(count(shared)==18 and stamp==version(),'Overlap or changed sources')
    doc = dict(source=stamp,prefix_checks=sum(len(x) for x in frozen.values()),
               shared_multi_xy5=count(shared),modes=modes)
    if OUT.exists():
        check(doc==json.loads(OUT.read_text('utf8')),'Nonreproducible aggregate')
    else:
        with OUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')
    for mode,groups0 in modes.items():
        for key in ('all','multi','single'):
            r=groups0[key]
            print(mode,key,r['n'],r['floor'],r['missing'],
                  [(a,r[a]['previous'],r[a]['xy'],r[a]['ceiling'],
                    *[tuple(r[a][k][f] for f in ('any','any_full','any_half','long_only'))
                      for k in ('gains','losses')]) for a in ('3','5')])
        print(groups0.get('posthoc_multi_5'))


if __name__=='__main__':
    main()
