"""Read development marks only for scoring a frozen, candidate-relative ranker."""
from collections import Counter
import numpy as np
from . import rank
from .run import HERE, require, mf, read, save, stamp, previous, pin

POLICIES = ('base','stable','positive')


def inputs():
    return dict(pin(), **{f:stamp(HERE / f) for f in
                           ('RANK.md','rank.py','rank_eval.py','../graph_walker/follow.py')})


def forecasts(paths, values, v, model):
    frames = list(rank.walk(paths,values,v))
    ranked = list(rank.predict(frames,model))
    n = len(v)//2
    truncated = list(rank.walk(paths,tuple(x[:n] if i<4 else x for i,x in enumerate(values)),v[:n]))
    small = list(rank.predict(truncated,model))
    require(small==ranked[:n], 'Forecast mismatch')
    result = {}
    for mode in POLICIES:
        full = rank.screen(paths,values[-1],frames,ranked,mode)
        part = rank.screen(paths,values[-1],truncated,small,mode)
        for x,y in zip(full[:3],part[:3],strict=True):
            np.testing.assert_array_equal(x[:n],y)
        result[mode] = full
    return frames,result


def count(paths, t, frames, displays, truth, audit):
    ix = previous(t,truth.time)
    for i in np.flatnonzero(truth.use):
        j = ix[i]
        if j<0 or truth.time[i]-t[j]>=.25+1.e-9:
            for s in audit.values():
                s.update(marks=1,missing=1)
            continue
        q = frames[j]
        d = lambda p: np.linalg.norm(p-truth.points[i])
        base,goal = (d(p[j]) for p in displays['base'][:2])
        rivals = [d(paths.position(*k)) for k in q.rivals]
        for mode,(out,wanted,edits,_) in displays.items():
            r = audit[mode]
            r.update(marks=1,active=int(edits[j]),available=int(bool(rivals)),
                     missing=int(not np.isfinite(out[j]).all()))
            for limit in (3,5):
                better = any(x<=limit for x in rivals)
                chosen = d(wanted[j])<=limit
                actual = d(out[j])<=limit
                row = dict(target=int(chosen),success=int(actual),
                   reachableTarget=int(goal<=limit or better), alternativeGain=int(goal>limit and better),
                   targetGain=int(goal>limit and chosen),targetLoss=int(goal<=limit and not chosen),
                   choiceLoss=int(not chosen and better), displayLoss=int(chosen and not actual),
                   gain=int(base>limit and actual),lost=int(base<=limit and not actual))
                r.update({k+str(limit):v for k,v in row.items()})


def eligible(u,b):
    return (u['hit5']>b['hit5'] and u['hit3']>=b['hit3'] and u['episodes']<=b['episodes']
            and u['episodes']==u['recovered'] and u['ends']>=b['ends']
            and u['afterHit']>=b['afterHit'] and not any(u[k] for k in
            ('missing','missingFrames','fast','endMissing','disconnected')))


def run():
    files = inputs()
    reg,pace,meta = rank.train()
    require(meta['pace']==read(mf.HERE/'freeze.json')['training'],'Velocity weights')
    save(HERE/'rank-lock.json',dict(fit=meta,inputs=files))
    print('Frozen',meta['counts'],flush=True)
    paths,_,walks = mf.validation()
    results = {k:[] for k in POLICIES}
    audit = {k:Counter() for k in POLICIES}
    for i,(obs,y) in enumerate(walks,1):
        values = mf.pace.prepare(obs)
        t = values[0]
        frames,displays = forecasts(paths,values,mf.pace.speed(values,pace),reg)
        count(paths,t,frames,displays,y,audit)
        for k,(out,_,_,stats) in displays.items():
            arg = dict(trace=out,sumESS=0,refreshes=0,fast=stats['fast'],missingFrames=stats['missingFrames'])
            r,d,c = mf.assess(t,arg,y)
            r.update(stats)
            results[k].append((r,d,c))
        if i%8==0:
            print(i,'walks',flush=True)
    summary = {k:mf.summarize(v,results['base']) for k,v in results.items()}
    b = summary['base']['display']
    for k,a in summary.items():
        s = a['display']
        del s['meanESS'], s['refreshes']
        require(s['marks']==audit[k]['marks']==1034,'Marks')
        for r in ('3','5'):
            require(s['hit'+r]==audit[k]['success'+r] and
                    s['hit'+r]-b['hit'+r]==audit[k]['gain'+r]-audit[k]['lost'+r], 'Display')
            require(audit[k]['target'+r]-audit['base']['target'+r]==
                    audit[k]['targetGain'+r]-audit[k]['targetLoss'+r], 'Goal')
        print(k,*(s[i] for i in ('edits','hit3','hit5','ends','afterHit','episodes','recovered')))
    original = read(mf.HERE/'metrics.json')['reference']
    for k,v in original['display'].items():
        if k not in ('changes','lagOver5','unlinked'):
            require(b[k]==v,'Reference changed '+k)
    for r in ('3','5'):
        require(audit['base']['target'+r]==original['stages'][r]['proposal'],'Target')
    require(inputs()==files,'Input changed')
    valid = eligible(summary['stable']['display'],b)
    save(HERE/'rank.json',dict(lock=stamp(HERE/'rank-lock.json'), arms=summary,audit=audit,
          reusedDevelopment=True,fieldVerified=False,testOpened=False,passed=valid,adopted=False))
    print('Eligible',valid)


if __name__=='__main__':
    run()
