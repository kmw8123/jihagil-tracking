"""Secondary analysis of display stability. Does not change the primary model."""
import json
import numpy as np
from . import fit,study
from altitude_transfer.pressure import switches,require

OUTPUT = fit.HERE/'steady.json'
POLICIES = {'twice':2,'four':4,'consensus':4}


def source():
    return study.source()|fit.stamp('STEADY.md steady.py aggregate.json')


def hold(online,alternate,name):
    require(online.shape==alternate.shape and online.shape[1]==3 and name in POLICIES,'Wrong screens')
    out = online.copy()
    shown = pending = None
    n = 0
    for i,level in enumerate(online[:,2]):
        if not np.isfinite(online[i]).all():
            shown = pending = None
            n = 0
            continue
        instant = name=='consensus' and level==alternate[i,2]
        if shown is None or shown==level or instant:
            shown = level
            pending = None
            n = 0
        else:
            n = n+1 if pending==level else 1
            pending = level
            if n>=POLICIES[name]:
                shown = level
                pending = None
                n = 0
        out[i,2] = shown
    return out


def verify(doc):
    evidence = json.loads(study.OUTPUT.read_text('utf8'))
    study.verify(evidence)
    require(doc['source']==source() and set(doc['grades'])==set(POLICIES),'Secondary source')
    for g in doc['grades'].values():
        for name,summary in g['groups'].items():
            base = evidence['groups'][name]['online']
            require(summary['n']==base['n'] and summary['missing']==base['missing'],'Changed scope')
            for key in ('floor','joint3','joint5'):
                q = summary[key]
                require(q['old']==base[key]['new'] and q['old']+q['gain']==q['new']+q['loss']
                        and q['loss']<=q['old'] and q['gain']<=base['n']-q['old'],'Paired gain')
        act = g['activity']
        require(act['first']==39 and act['hit']==g['groups']['change']['floor']['new']
                and act['switches']>=act['returns10']>=0,'Transitions')


def run():
    sig = source()
    rows,meta = study.prepare()
    groups,activity = study.grade(rows)
    require(json.loads(study.OUTPUT.read_text('utf8'))==
            dict(source=study.source(),groups=groups,activity=activity,coverage=meta),'Primary replay')
    results = {}
    for name in POLICIES:
        paths = []
        for s,i,d,v in rows:
            a,b = v['online'],v['no_motion']
            output = hold(a,b,name)
            n = len(a)//2
            np.testing.assert_array_equal(hold(a[:n],b[:n],name),output[:n])
            np.testing.assert_array_equal(output[:,:2],a[:,:2])
            np.testing.assert_array_equal(np.isfinite(output),np.isfinite(a))
            paths.append((s,i,d,v|dict(trace=a,online=output)))
        scores,movement = study.grade(paths)
        results[name] = dict(groups={k:g['online'] for k,g in scores.items()},activity=movement['all']['online'])
        print(name,results[name]['groups']['all'],results[name]['activity'],flush=True)
    doc = dict(source=sig,grades=results)
    verify(doc)
    fit.freeze(OUTPUT,doc)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        run()
