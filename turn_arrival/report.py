"""Attach only aggregate counts, source hashes and reproducibility checks."""
import json
from . import train,predict,winding,replay,evaluate,map_eval
from .storage import HERE,OUT,MODES,read,hashfile


def check_counts(c):
    if (c['matched']+c['extra']!=c['fired'] or c['matched']+c['missed']!=c['references']
            or c['timely']+c['late']!=c['matched']):
        raise ValueError('Incorrect pairing')


def check_scores(m,outer=False):
    keys=set(m['scores'])
    for scope,n in (('scores',691),('hands',260),('site',288),('present',144),('absent',144)):
        a=m[scope]
        if set(a)!=keys:
            raise ValueError('Incomplete comparisons')
        for k,s in a.items():
            if (s['references']!=n or not 0<=s['pass3']<=s['pass5']<=s['floor_count']<=n
                or s['missing'] or s['wrong_both']+s['wrong_floor_only']+s['floor_count']!=n
                or s['wrong_xy_only']+s['pass5']!=s['floor_count']):
                raise ValueError('Incorrect score')
            for d in ('3','5'):
                c=s['vs_baseline'][d+'m']
                if s['pass'+d]-a['baseline']['pass'+d]!=c['gain']-c['loss']:
                    raise ValueError('Paired drift')
    for k,v in m['scores'].items():
        if (m['motion'][k]['ticks']!=56533 or v['changes']!=98 or
            m['strata'][k]['places']['groups']!=163 or m['strata'][k]['routes']['groups']!=25):
            raise ValueError('Wrong inputs')
        for key in ('pass3','pass5','floor_count','changes_joint'):
            if (m['absent'][k][key]+m['present'][k][key]!=m['site'][k][key] or
                   v[key]-m['site'][k][key]!=m['scores']['baseline'][key]-m['site']['baseline'][key]):
                raise ValueError('Unexpected change outside the study')
        if outer:
            a=m['areas'][k]
            if (sum(z['n'] for z in a.values())!=691 or sum(z['pass5'] for z in a.values())!=v['pass5']
                   or sum(z['floor'] for z in a.values())!=v['floor_count']):
                raise ValueError('Area totals')
    for c in m.get('events',{}).values():
        check_counts(c)


def report():
    trained=train.trained()[0]
    wind=winding.trained()[0]
    files=[predict.predictions(),read('wind_pred'),read('replay')]
    for m in (trained,wind):
        if max(m['grid'],key=lambda x:(train.merit(m['validation'][m['grid'].index(x)]),
            -m['validation'][m['grid'].index(x)]['extra'],x))!=m['chosen']:
            raise ValueError('Threshold drift')
        for c in m['validation']:
            check_counts(c)
            if c['references']!=192:
                raise ValueError('Wrong training events')
    a,b,views=files
    if (a['weights']!=trained['weights'] or b['weights']!=wind['weights']
            or views['events']!=a['weights'] or views['wind']!=b['weights']
            or views['source']!=replay.signature() or b['source']!=winding.signature()):
        raise ValueError('Weight or code drift')
    for m,n in zip(files,[24,24,252],strict=True):
        entries=m.pop('files')
        if len(entries)!=n:
            raise ValueError('Incomplete cache')
        for name,digest in entries.items():
            if hashfile(OUT/name)!=digest:
                raise ValueError('Cache changed')
    score=read('evaluation')
    maps=read('map')
    if (score['source']!=evaluate.signature() or maps['source']!=map_eval.signature()
            or maps['checks']!=24 or a['checks']+b['checks']!=144):
        raise ValueError('Repeat evaluation')
    for mode in MODES:
        check_scores(score['modes'][mode])
        check_scores(maps['modes'][mode],True)
        for key in ('scores','site','absent','present','hands','strata','switches','motion'):
            if maps['modes'][mode][key]['baseline']!=score['modes'][mode][key]['baseline']:
                raise ValueError('Mismatched reference')
    return dict(training=trained,winding=wind,direct_predictions=a,turn_predictions=b,
                replay=views,evaluation=score,exterior=maps,manifest={
                    k:hashfile(HERE/k) for k in ('report.py','PLAN.md','EXTERIOR.md')})


if __name__=='__main__':
    data=report()
    (HERE/'metrics.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n','utf8',newline='\n')
    print('Verified',list(data['evaluation']['modes']))
