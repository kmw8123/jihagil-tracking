"""Replay each policy on all development ticks before scoring at sparse references."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import prepare as p, history as h, predict
from turn_arrival.evaluate import measure
from wall_field import control as c
from .consensus import replay

HERE=Path(__file__).resolve().parent


def source():
    return {k:p.hashfile(HERE/k) for k in ('PLAN.md','consensus.py','evaluate.py','crossfit.py')} | {
        'encoder':p.hashfile(Path(h.__file__)), 'control':p.hashfile(c.HERE/'metrics.json')}


def receiver(w):
    fields=(*h.PACKET,'t','valid','mag')
    return {k:w[k] for k in fields}|dict(selected=w.get('selected',np.zeros(len(w['time']),bool)))


def paired(rows):
    result={}
    for key in rows[0][1]:
        a=np.vstack([table['baseline'] for _,table in rows]).astype(bool)
        b=np.vstack([table[key] for _,table in rows]).astype(bool)
        t=a[:,4]
        result[key]=dict(references=len(a),pass3=int(b[:,0].sum()),pass5=int(b[:,1].sum()),
                         floor=int(b[:,2].sum()),changes=int(t.sum()),first_floor=int(b[t,2].sum()),
                         first_5m=int(b[t,1].sum()))
        for name,i in [('3m',0),('5m',1),('level',2)]:
            result[key][name]=dict(gain=int((b[:,i]&~a[:,i]).sum()),loss=int((a[:,i]&~b[:,i]).sum()))
    return result


def run(files,ctrl):
    old=json.loads((c.HERE/'metrics.json').read_text('utf8'))['modes']
    modes=c.MODES
    rows,absent=[{m:[] for m in modes} for _ in range(2)]
    actions,stats,changes=[{m:{} for m in modes} for _ in range(3)]
    year=None
    checks=0
    for job in c.pm.jobs():
        if job[1]!='validation':
            raise ValueError('Development only')
        if year!=job[0]:
            year=job[0]
            keys,bank=predict.survey(year,files)
        raw=c.inputs(job,ctrl['files'])
        w=receiver(p.load(job,files))
        np.testing.assert_array_equal(w['t'],raw['t'])
        with np.load(c.pm.cache(job,'full'),allow_pickle=False) as q:
            pressure=bool(q['pressure'])
            np.testing.assert_array_equal(w['t'],q['t'])
        frozen={}
        for j,m in enumerate(modes):
            s,v=raw[m],raw['v'][j]
            mode='full' if m=='fast' else m
            views,usage=replay(s,v,w,mode,keys,bank,pressure)
            n=len(v)//2
            early,_=replay(s[:n],v[:n],predict.truncate(w,n),mode,keys,bank,pressure)
            for k in views:
                np.testing.assert_allclose(views[k][:n],early[k],rtol=0.,atol=1.e-7)
                if pressure or mode!='full':
                    np.testing.assert_allclose(views[k],s,rtol=0.,atol=1.e-7)
            checks+=1
            for k,u in usage.items():
                actions[m].setdefault(k,Counter()).update(u)
            measure(dict(screen=s,active=v),views,stats[m],changes[m])
            frozen[m]=views
        # This is the only consumer of the development reference coordinates.
        for m,views in frozen.items():
            item=c.ctl.score_walk(job,raw,views)
            rows[m].append(item)
            if not pressure:
                absent[m].append(item)
    result={}
    if checks!=252:
        raise ValueError('Incomplete replay')
    for m in modes:
        score=c.ctl.summary(rows[m])
        if any(score['baseline'][k]!=v for k,v in old[m]['scores']['baseline'].items() if k!='vs_baseline'):
            raise ValueError('Baseline drift')
        summary=paired(rows[m])
        for k,r in score.items():
            a=stats[m][k]
            a['ratio']=round(a.pop('distance')/a.pop('imu'),6)
            if r['references']!=691 or r['changes']!=98 or r['missing'] or r['pass5']!=summary[k]['pass5']:
                raise ValueError('Score mismatch')
            b=changes[m][k]
            print(m,k,r['pass3'],r['pass5'],r['floor_count'],r['changes_joint'],b['changes'],b['10s'],flush=True)
        result[m]=dict(scores=score,paired=summary,absent=paired(absent[m]),
                       absent_walks=len(absent[m]),motion=stats[m],switches=changes[m],usage=actions[m])
    if result['fast']['scores']['baseline']['pass5']!=647:
        raise ValueError('Incorrect reference')
    return dict(modes=result,prefix_checks=checks)


def main():
    from .crossfit import survey_check
    signature=source()
    ctrl=c.load('control')
    files=p.ready()
    if ctrl['source']!=c.source():
        raise ValueError('Control changed')
    training=survey_check(files,ctrl,receiver,paired)
    print('train',training['walks'],training['scores']['joint'],flush=True)
    result=run(files,ctrl)
    if signature!=source():
        raise ValueError('Code changed during replay')
    (HERE/'metrics.json').write_text(json.dumps(dict(source=signature,training=training,**result),
        allow_nan=False,indent=2)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
