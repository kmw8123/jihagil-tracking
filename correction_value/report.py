"""Publish aggregate-only paired evidence after checking code, weights and replays."""
import json
from field_turn.report import validate
from . import predict,evaluate,bound,train,sources,adaptive
from .controller import POLICIES
from .storage import HERE,OUT,MODES,read,previous,hashfile


def check(m,ref,limits):
    validate(m,dict(scores=dict(single=ref['scores']['baseline']),
                    hands=dict(single=ref['hands']['baseline'])),ref['strata']['baseline'])
    if m['motion']['baseline']!=ref['motion']['baseline']:
        raise ValueError('Changed display')
    if set(m['scores'])!={'baseline',*POLICIES} or set(m['decisions'])!=set(POLICIES):
        raise ValueError('Missing comparisons')
    for c in m['decisions'].values():
        if not 0<=c['starts']<=c['selected']<=56533 or not 0<=c['active']<=56533:
            raise ValueError('Decision counters')
    a=limits['errors']
    d=m['diagnostic']
    if d['xy_miss']!=a['count'] or d['same_floor']!=m['scores']['baseline']['floor_count']:
        raise ValueError('Different errors')
    if not (0<=d['started_gain']<=d['selected_gain']<=d['rank_gain']<=d['can_gain']<=d['xy_miss']):
        raise ValueError('Opportunity accounting')
    for key in ('errors','far'):
        a=limits[key]
        if not (0<=a['renewed']<=a['strong_prior']<=a['endorsed']<=a['finish']
                <=a['near']<=a['distance_only']<=a['count']):
            raise ValueError('Limits disagree')
        for name in ('any_','high_'):
            seq=[a[name+str(s)] for s in (2,4,8,12,20)]
            if seq!=sorted(seq) or seq[-1]>a['finish']:
                raise ValueError('Bad horizon counts')


def report():
    fit=train.trained()[0]
    preds=predict.predictions()
    files=preds.pop('files')
    for f,h in files.items():
        if hashfile(OUT/f)!=h:
            raise ValueError('Different replay file')
    b=read('bound')
    scores=read('evaluation')
    if (scores['source']!=evaluate.signature() or b['source']!=bound.signature()
            or fit['weights']!=scores['weights'] or preds['checks']!=28
            or preds['ticks']!=226132 or len(files)!=252):
        raise ValueError('Rebuild evidence')
    controls=previous()['evaluation']['modes']
    for mode in MODES:
        check(scores['modes'][mode],controls[mode],b['modes'][mode])
    extra=read('sources')
    if extra['source']!=sources.signature() or extra['weights']!=fit['weights']:
        raise ValueError('Changed source check')
    for mode in MODES:
        ref=controls[mode]
        item=extra['modes'][mode]
        validate(item,dict(scores=dict(single=ref['scores']['baseline']),
                           hands=dict(single=ref['hands']['baseline'])),ref['strata']['baseline'])
        if set(item['scores'])!={'baseline',*(r+'_'+g for r in sources.RULES for g in sources.GROUPS)}:
            raise ValueError('Incomplete ablation')
        for r in sources.RULES:
            chosen=lambda g:item['decisions'][r+'_'+g]['selected']
            if chosen('external')!=chosen('magnetic')+chosen('radio'):
                raise ValueError('Overlapping sources')
            if mode=='none' and chosen('radio')!=0:
                raise ValueError('Radio leak')
    switch=read('adaptive')
    if switch['source']!=adaptive.signature() or switch['weights']!=fit['weights']:
        raise ValueError('Changed adaptive evaluation')
    for mode in MODES:
        item=switch['modes'][mode]
        ref=controls[mode]
        validate(item,dict(scores=dict(single=ref['scores']['baseline']),
                           hands=dict(single=ref['hands']['baseline'])),ref['strata']['baseline'])
        if set(item['scores'])!={'baseline','power','magnetic','blend','persistent'}:
            raise ValueError('Missing adaptive evaluation')
    return dict(training=fit,predictions=preds,bound=b,evaluation=scores,exploratory=extra,adaptive=switch,
                report=hashfile(HERE/'report.py'),plan=hashfile(HERE/'PLAN.md'))


if __name__=='__main__':
    data=report()
    (HERE/'metrics.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n','utf8',newline='\n')
    print('Verified',len(data['evaluation']['modes']),'reception modes')
