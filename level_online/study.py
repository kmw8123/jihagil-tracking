"""Calibrate at the sensor layer and change only the displayed floor."""
from collections import Counter,defaultdict
import json
import numpy as np
from level_trace import model as trace,study as previous
from altitude_transfer.pressure import survey,require,switches
from altitude_transfer.study import latency,compare
from route_transfer import site17 as site
from route_transfer.evaluate import truth
from paired.score import evaluate
from . import fit,model

ARMS = ('damp','scan','trace','no_motion','online')
OUTPUT = fit.HERE/'aggregate.json'


def source():
    return fit.source()|fit.stamp('study.py weights.json ../level_trace/study.py ../level_trace/aggregate.json '
            '../altitude_transfer/study.py ../survey_reverse/cross.py ../route_transfer/evaluate.py '
            '../tracking/evaluate.py ../paired/score.py')


def fixed():
    doc = json.loads(previous.OUTPUT.read_text('utf8'))
    previous.verify(doc)
    return doc


def expand(base,w,raw,net,profile,weights):
    n = len(base)
    if len(net['levels'])==1:
        return {k:base.copy() for k in fit.BRANCHES}
    obs = previous.features(w,n)
    now = obs['t'][-1]
    prefix = {k:v[v[:,0]<=now] for k,v in raw.items()}
    x,live = model.features(obs,prefix,w['start'][3],net,profile)
    return {k:model.apply(base,model.predict(x[k],weights[k]),live,net['levels']) for k in fit.BRANCHES}


def prepare():
    """All nine measurement histories. No development reference or fitted output persisted."""
    weights = fit.load()
    ctrl = fixed()
    manifest = site.ready()
    nets,profiles = {},{}
    for s in site.SITES:
        train = site.training(s,manifest)
        nets[s] = trace.train(train)
        rows = []
        for w,name in zip(train,site.codes(s,'train'),strict=True):
            with np.load(site.release.SITE/'train'/(name+'.npz'),allow_pickle=False) as f:
                rows.append((w['mark'],f['PRES']))
        profiles[s] = survey(rows)
    locked,counts = previous.replay(nets,ctrl['training'],manifest)
    require(counts==ctrl['counts'],'Input coverage changed')
    result = []
    metrics = Counter()
    for s,name,t,origin,views,group,_ in locked:
        i = site.codes(s,'validation').index(name)
        w = site.load(s,name,manifest)
        raw = fit.sensors(s,'validation',name)
        require('mark' not in w and 'z' not in w,'Unexpected reference')
        base = views['trace']
        full = expand(base,w,raw,nets[s],profiles[s],weights)
        half = expand(base[:len(t)//2],w,raw,nets[s],profiles[s],weights)
        for k,v in full.items():
            np.testing.assert_array_equal(v[:len(t)//2],half[k])
            np.testing.assert_array_equal(v[:,:2],base[:,:2])
            np.testing.assert_array_equal(np.isfinite(v),np.isfinite(base))
            changed = np.isfinite(v[:,2])&(v[:,2]!=base[:,2])
            metrics.update({k:int(changed.sum())})
        metrics.update(walks=1,ticks=len(t),pressure=int(group=='pressure'),
                       accelerometer=int(bool(len(raw['ACCE']))),gyro=int(bool(len(raw['GYRO']))))
        data = dict(t=t,origin=origin,base=base,has_pressure=group=='pressure',multi=len(nets[s]['levels'])>1)
        result.append((s,i,data,views|full))
    return result,dict(metrics)


def grade(rows):
    flags,series = defaultdict(list),defaultdict(list)
    activity = defaultdict(lambda:defaultdict(Counter))
    for s,i,d,views in rows:
        require(s in site.SITES and 0<=i<len(site.codes(s,'validation')),'Development only')
        y = truth(s,i)
        changed = np.diff(y[:,3])!=0
        has,multi = d['has_pressure'],d['multi']
        groups = dict(all=True,pressure=has,absent=not has,multi_pressure=multi and has,
                      multi_absent=multi and not has,single=not multi)
        for k,active in groups.items():
            flags[k].append(np.full(len(changed),active,bool))
        flags['change'].append(changed)
        flags['same'].append(~changed)
        flags['pressure_change'].append(changed & has)
        flags['absent_change'].append(changed & (not has))
        for k,q in views.items():
            e = evaluate(d['t'],q,y,d['origin'])
            series[k].append(e)
            for name,active in groups.items():
                if active:
                    activity[name][k].update(switches(q[:,2]))
                    activity[name][k].update(latency(d['t'],q[:,2],y,e[:,1]))
    results = {}
    scores = {k:np.vstack(v) for k,v in series.items()}
    for name,m in flags.items():
        idx = np.concatenate(m)
        results[name] = {k:compare(scores['trace'][idx],scores[k][idx]) for k in ARMS}
        results[name]['added_motion'] = compare(scores['no_motion'][idx],scores['online'][idx])
    return results,{k:dict(v) for k,v in activity.items()}


def verify(doc):
    ctrl = fixed()
    g,meta = doc['groups'],doc['coverage']
    require(doc['source']==source() and meta['walks']==9 and meta['ticks']==14739 and
            meta['pressure']==5 and meta['accelerometer']==9 and meta['gyro']==6,'Input scope')
    for key,base in [('all','all'),('change','change'),('same','same'),('absent','absent'),
                     ('pressure','pressure'),('multi_absent','eligible'),('absent_change','eligible_change')]:
        for k in ('floor','joint3','joint5'):
            for old in ('scan','trace'):
                require(g[key][old][k]['new']==ctrl['groups'][base][old][k]['new'] and
                        g[key]['damp'][k]['new']==ctrl['groups'][base][old][k]['old'],'Frozen control')
    for name,arms in g.items():
        require(set(arms)==set(ARMS)|{'added_motion'},'Unknown arm')
        for k,v in arms.items():
            for score in ('floor','joint3','joint5'):
                value = v[score]
                anchor = 'no_motion' if k=='added_motion' else 'trace'
                require(value['old']==arms[anchor][score]['new'] and
                        value['old']+value['gain']==value['new']+value['loss'] and
                        0<=value['loss']<=value['old'] and
                        0<=value['gain']<=v['n']-v['missing']-value['old'],'Paired results')
                if name=='single':
                    require(not value['gain'] and not value['loss'],'Single floor')
                if k=='added_motion':
                    require(value['new']==arms['online'][score]['new'],'Ablation')
    for k in ARMS:
        require(g['all'][k]['n']==607 and g['all'][k]['missing']==2 and g['change'][k]['n']==39,
                'Coverage')
        for full,parts in [('all',('pressure','absent')),('all',('change','same')),
                           ('all',('multi_pressure','multi_absent','single')),
                           ('change',('pressure_change','absent_change'))]:
            for score in ('floor','joint3','joint5'):
                for measure,n in g[full][k][score].items():
                    require(n==sum(g[a][k][score][measure] for a in parts),'Partition')
        for scope,key in [('all','change'),('pressure','pressure_change'),('absent','absent_change')]:
            v = doc['activity'][scope][k]
            require(v['first']==g[key][k]['n']==v['hit']+v['by10']+v['censored']+v['not_seen']
                    and g[key][k]['floor']['new']==v['hit'] and 0<=v['returns10']<=v['switches'],'Transitions')
            if k in ('damp','scan','trace'):
                require(v==ctrl['activity'][scope][k],'Changed activity')


def main():
    stamp = source()
    rows,meta = prepare()
    g,activity = grade(rows)
    doc = dict(source=stamp,groups=g,coverage=meta,activity=activity)
    verify(doc)
    fit.freeze(OUTPUT,doc)
    print(g['all']['online'],g['all']['added_motion'],activity['all']['online'],flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
