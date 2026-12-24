"""Frozen half-second model, with independent optical scoring after motion prediction."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from carry_accumulation import report as reference, sensors
from carry_cap.records import require
from carry_heading import training as tr

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'aggregate.json'
COMPARE = ('still','corrected','magnetic')
BANDS = ('le3','over3_to5','over5','over3','all')


def source():
    files = ('PLAN.md study.py ../carry_accumulation/aggregate.json ../carry_accumulation/diagnostic.json '
             '../carry_accumulation/sensors.py ../carry_accumulation/report.py ../carry_cap/records.py '
             '../carry_heading/weights.json ../carry_heading/model.py ../carry_heading/training.py '
             '../magnetic_carry/study.py').split()
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in files}


def original():
    old = json.loads(reference.OUTPUT.read_text('utf8'))
    reference.verify(old,json.loads(reference.DIAGNOSTIC.read_text('utf8')))
    return old['groups']


def replay(w,field,models):
    start,bearing,truth = tr.reference(w)
    require(start is not None,'No launch')
    movement,_ = sensors.moves(w.acc,w.gyro,field,start,models)
    xy,_,_ = w.grid()
    p = (xy[:,0]+1j*xy[:,1])[2*start:]
    motion = {k:v[:len(p)-1]*bearing for k,v in movement['half'].items()}
    return prepare(p-p[0],truth['half'][1][2*start:],motion)


def prepare(p,ok,motion):
    n = len(p)-1
    require(p.shape==(n+1,) and n>0 and p[0]==0 and ok.shape==(n,) and ok.dtype==bool
            and np.isfinite(np.diff(p)[ok]).all() and set(motion)==set(reference.BASE)-{'still'}
            and all(v.shape==(n,) and np.isfinite(v).all() for v in motion.values()),'Alignment')
    valid = np.isfinite(p[1:])
    vectors = dict(motion,still=np.zeros(n,complex))
    endpoints = dict(target=p[1:][valid],**{k:v.cumsum()[valid] for k,v in vectors.items()})
    j = np.arange(n//10*10).reshape(-1,10)
    eligible = j[ok[j].all(axis=1)]
    d = np.diff(p)[eligible]
    windows = dict(target=d.sum(1),length=abs(d).sum(1))
    for name in COMPARE:
        a = vectors[name][eligible]
        windows[name] = a.sum(1)
        windows[name+'_length'] = abs(a).sum(1)
    return dict(endpoint=endpoints,window=windows,excluded=int((~valid).sum()),
                missing=len(j)-len(d),tail=n%10)


def band_masks(distance):
    return dict(le3=distance<=3.,over3_to5=(distance>3.)&(distance<=5.),
                over5=distance>5.,over3=distance>3.,all=np.ones(len(distance),bool))


def rounded(x):
    return round(float(x),5)


def metric(target,pred,axis=False):
    require(len(target)>0 and np.isfinite(target).all() and np.isfinite(pred).all()
            and target.shape==pred.shape,'Invalid paired predictions')
    e = pred-target
    size = abs(target)
    error = abs(e)
    row = dict(mae=rounded(error.mean()),pass3=int((error<=3.).sum()),pass5=int((error<=5.).sum()),
               better=int((error<size-1.e-8).sum()),worse=int((error>size+1.e-8).sum()),
               net_pct=rounded(100*error.sum()/size.sum()) if size.sum()>0 else None)
    if axis:
        require((size>3.).all(),'Short axis')
        local = e*target.conjugate()/size
        row.update(along=rounded(local.real.mean()),absolute_along=rounded(abs(local.real).mean()),
                   across=rounded(abs(local.imag).mean()))
    return row


def section(data,mask,axis):
    counts = [int(m.sum()) for m in mask]
    out = dict(n=sum(counts),records=sum(x>0 for x in counts))
    if not out['n']:
        return out
    def select(key):
        return np.concatenate([r[key][m] for r,m in zip(data,mask,strict=True)])
    target = select('target')
    out['average_net_m'] = rounded(abs(target).mean())
    out['methods'] = {k:metric(target,select(k),axis) for k in COMPARE}
    if 'length' in data[0]:
        length = select('length')
        require((length>=2.5).all(),'Short path')
        out['average_path_m'] = rounded(length.mean())
        for k,v in out['methods'].items():
            v['path_error_pct'] = rounded(100*abs(select(k)-target).sum()/length.sum())
            v['path_estimate_pct'] = rounded(100*select(k+'_length').sum()/length.sum())
    return out


def group(rows):
    points = [r['endpoint'] for r in rows]
    distance = [band_masks(abs(p['target'])) for p in points]
    result = {k:section(points,[d[k] for d in distance],k not in ('all','le3')) for k in BANDS}
    windows = [r['window'] for r in rows]
    active = [v['length']>=2.5 for v in windows]
    far = [m & (abs(v['target'])>3) for m,v in zip(active,windows,strict=True)]
    window = dict(moving=section(windows,active,False),moving_over3=section(windows,far,True),
                  slower=sum(int((~m).sum()) for m in active),missing=sum(r['missing'] for r in rows),
                  tail_ticks=sum(r['tail'] for r in rows))
    return dict(records=len(rows),excluded=sum(r['excluded'] for r in rows),
                endpoint=result,window=window)


def check_original(rows,control):
    pairs = [r['endpoint'] for r in rows]
    target = np.concatenate([p['target'] for p in pairs])
    err = {k:abs(np.concatenate([p[k] for p in pairs])-target) for k in reference.BASE}
    require(len(target)==control['n'] and sum(r['excluded'] for r in rows)==control['excluded']
            and {k:reference.compare(v,err['corrected']) for k,v in err.items()}==control['scores'],
            'Frozen model control changed')


def verify_group(g):
    a,w = g['endpoint'],g['window']
    require(set(a)==set(BANDS) and a['all']['n']>0 and g['records']>0,'Missing parts')
    for key,left,right in [('all','le3','over3'),('over3','over3_to5','over5')]:
        require(a[key]['n']==a[left]['n']+a[right]['n'],'Partition failure')
        for k in COMPARE:
            for count in ['pass3','pass5','better','worse']:
                read = lambda part:a[part].get('methods',{}).get(k,{}).get(count,0)
                require(read(key)==read(left)+read(right),'Count mismatch')
    require(10*(w['moving']['n']+w['slower']+w['missing'])+w['tail_ticks']==a['all']['n']+g['excluded']
            and w['moving']['n']>=w['moving_over3']['n'],'Incomplete windows')
    for row in [*a.values(),w['moving'],w['moving_over3']]:
        n = row['n']
        require(0<=row['records']<=min(n,g['records']),'Wrong record count')
        if not n:
            require('methods' not in row,'Metrics for empty sample')
            continue
        require(set(row['methods'])==set(COMPARE),'Missing arm')
        for k,v in row['methods'].items():
            require(0<=v['pass3']<=v['pass5']<=n and 0<=v['better']<=n-v['worse']<=n,
                    'Invalid paired counts')
            if k=='still':
                require(v['better']==v['worse']==0 and v['mae']==row['average_net_m'],'Moving control')
                if 'along' in v:
                    require(v['along']==-v['mae'] and v['across']==0 and not v['pass3'],'Control axis')
    still = a['all']['methods']['still']
    require(still['pass3']==a['le3']['n'] and still['pass5']==a['all']['n']-a['over5']['n'],
            'Threshold changed')


def verify(doc):
    old = original()
    groups = doc['groups']
    require(doc['source']==source() and old.keys()==groups.keys(),'Version drift')
    entries = []
    for ds,modes in groups.items():
        require(old[ds].keys()==modes.keys(),'Missing condition')
        for k,g in modes.items():
            entries.append(g)
            verify_group(g)
            ref = old[ds][k]['half']
            p = g['endpoint']['all']
            require(g['records']==old[ds][k]['records'] and p['n']==ref['n'] and
                    g['excluded']==ref['excluded'],'Mismatch to earlier coverage')
            for method,arm in p['methods'].items():
                require(all(arm[x]==ref['scores'][method][x] for x in ('mae','pass3','pass5')),
                        'Mismatch to earlier result')
    total = doc['pooled']
    verify_group(total)
    require(total['records']==sum(g['records'] for g in entries)==43,'Record count')
    for category,keys in [('endpoint',BANDS),('window',('moving','moving_over3'))]:
        for k in keys:
            p = total[category][k]
            rows = [g[category][k] for g in entries if g[category][k]['n']]
            for s in ('n','records'):
                require(p[s]==sum(q[s] for q in rows),'Pooled mismatch')
            for arm,v in p.get('methods',{}).items():
                for s in ('pass3','pass5','better','worse'):
                    require(v[s]==sum(q['methods'][arm][s] for q in rows),'Pooled count mismatch')


def main():
    stamp = source()
    controls = original()
    models = json.loads(tr.WEIGHTS.read_text('utf8'))['models']
    groups = defaultdict(lambda:defaultdict(list))
    for i,(w,field) in enumerate(sensors.paired(),1):
        groups[w.dataset][w.mode].append(replay(w,field,models))
        if i%10==0:
            print('Compared',i,flush=True)
    pooled = []
    result = {}
    for ds,modes in groups.items():
        result[ds] = {}
        for name,rows in modes.items():
            check_original(rows,controls[ds][name]['half'])
            result[ds][name] = group(rows)
            pooled.extend(rows)
    doc = dict(source=stamp,groups=result,pooled=group(pooled))
    verify(doc)
    tr.freeze(OUTPUT,doc)
    print('Reproduced all prior scores and verified new partitions')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
