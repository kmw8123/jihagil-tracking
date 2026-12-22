"""Compute paired changes and drawing consistency after freezing all development predictions."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from turn_arrival.evaluate import measure
from field_turn.audit import aggregate,details
from . import control as c,atlas,train,predict


def prior():
    return json.loads((c.HERE.parent/'turn_arrival'/'metrics.json').read_text('utf8'))['exterior']['modes']


def compare(layers,screen,idx,truth):
    count=Counter()
    z=screen[:,0]+1j*screen[:,1]
    labels=np.zeros(len(screen),np.int32)
    for f,layer in layers.items():
        i=np.flatnonzero(screen[:,2]==f)
        a,b,tags,valid=layer.at(z[i])
        labels[i]=tags
        off=(abs(a-z[i])>.7)&valid
        count.update(level_ticks=len(i),raster_ticks=int(valid.sum()),far=int(off.sum()),
                   far_surveyed=int(((abs(b-z[i])>.7)&valid).sum()))
        j=np.flatnonzero(screen[idx,2]==f)
        r,_,_,ok=layer.at(z[idx[j]])
        x=z[idx[j]]
        ref=truth[j]
        failed=abs(x-ref)>5.
        away=ok&(abs(x-r)>.7)
        count.update(level_markers=len(j),far_markers=int(away.sum()),
                     failures_in_level=int(failed.sum()),far_failures=int((failed&away).sum()))
    same=screen[:-1,2]==screen[1:,2]
    crossing=(labels[:-1]!=labels[1:])&(labels[:-1]>0)&(labels[1:]>0)&same
    count.update(direct_component_changes=int(crossing.sum()))
    return count


def coverage(views,q,i,table):
    good=table['baseline'][:,2].astype(bool)
    fail=good&~table['baseline'][:,1].astype(bool)
    ok=q['available'][i]
    counters=Counter(eligible=int(ok.sum()),eligible_failed_xy=int((ok&fail).sum()),
                     failed_xy=int(fail.sum()))
    for k in views:
        t=table[k][:,1].astype(bool)
        base=table['baseline'][:,1].astype(bool)
        counters.update({k+'_gains':int((t&~base).sum()),k+'_losses':int((~t&base).sum())})
    return counters


def summary(rows,people,stats,changes,raster,sub,ref):
    scores=c.ctl.summary(rows)
    for k,s in scores.items():
        if (s['floor_count']!=ref['floor_count'] or s['references']!=691 or
               s['wrong_xy_only']+s['pass5']!=s['floor_count'] or s['missing'] or
               s['pass3']>s['pass5'] or s['changes']!=98 or changes[k]['changed_ticks']):
            raise ValueError('Invalid score')
        for d in (3,5):
            delta=s['vs_baseline'][f'{d}m']
            if s['pass'+str(d)]-ref['pass'+str(d)]!=delta['gain']-delta['loss']:
                raise ValueError('Bad pairing')
    for key in ref:
        if key!='vs_baseline' and scores['baseline'][key]!=ref[key]:
            raise ValueError('Reference mismatch '+key)
    for a in stats.values():
        a['ratio']=round(a.pop('distance')/a.pop('imu'),6)
    return dict(scores=scores,strata=aggregate(rows,people),motion=stats,
                switches=changes,drawing=raster,coverage=sub)


def main():
    ctrl,maps=train.check()
    model=train.trained()[0]
    preds=c.load('predictions')
    if preds['source']!=predict.version() or preds['weights']!=model['weights'] or preds['checks']!=63:
        raise ValueError('Update predictions')
    ref=prior()
    log=dict(source=c.hashfile(c.HERE/'score.py'),training=model,survey=maps['survey'],
             predictions={k:v for k,v in preds.items() if k!='files'},modes={})
    areas={m:{} for m in c.MODES}
    rows={m:[] for m in c.MODES}
    stats={m:{} for m in c.MODES}
    changes={m:{} for m in c.MODES}
    sub={m:{} for m in c.MODES}
    people=[]
    year=None
    for job in c.pm.jobs():
        if year!=job[0]:
            year=job[0]
            layers=atlas.load(year,4,maps)
        w=c.inputs(job,ctrl['files'])
        candidates={}
        for j,m in enumerate(c.MODES):
            q=c.verified(predict.path(job,m),preds['files'])
            s=w[m]
            views=predict.views(s,q)
            candidates[m]=(views,q)
            measure(dict(screen=s,active=w['v'][j]),views,stats[m],changes[m])
        with np.load(c.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        people.append(details(job,w,dict(active=w['v'][0],screen=w['full']),y))
        idx,truth=c.pm.clock(w,y)
        for m,(views,q) in candidates.items():
            item=c.ctl.score_walk(job,w,views)
            rows[m].append(item)
            for k,s in views.items():
                areas[m].setdefault(k,Counter()).update(compare(layers,s,idx,truth))
            sub[m].setdefault(year,Counter()).update(coverage(views,q,idx,item[1]))
    for m in c.MODES:
        r=summary(rows[m],people,stats[m],changes[m],areas[m],sub[m],ref[m]['scores']['propagated'])
        log['modes'][m]=r
        print(m,'3m 5m gain loss reversals off-area',flush=True)
        for k,z in r['scores'].items():
            a=z['vs_baseline']['5m']
            print(k,z['pass3'],z['pass5'],a['gain'],a['loss'],r['motion'][k]['reverse'],
                  areas[m][k]['far'],flush=True)
    if preds['source']!=predict.version() or c.hashfile(c.HERE/'score.py')!=log['source']:
        raise ValueError('Source changed')
    (c.HERE/'metrics.json').write_text(json.dumps(log,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
