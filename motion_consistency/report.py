"""Write public aggregate metrics after checking split, versions and paired counts."""
import json
from . import fit,evaluate,verify,replay,followup,conflict_test,paired
from .control import HERE,ARMS,result,hashfile,load_control
from field_timing.report import check


def validate():
    load_control()
    data={k:result(k) for k in ('evaluation','followup','guard','paired','verified','stream','overlap','sources')}
    first=data['evaluation']
    if (first['training']!=fit.model()[0] or data['verified']['model']!=first['training']['model']
            or data['verified']['evaluation']!=evaluate.sources()):
        raise ValueError('Wrong model or source')
    for name,sig in [('evaluation',evaluate.sources()),('followup',followup.signature()),
                     ('guard',conflict_test.signature()),('paired',paired.signature()),
                     ('verified',verify.signature()),('stream',replay.signature()),
                     ('overlap',hashfile(HERE/'overlap.py')),('sources',hashfile(HERE/'sources.py'))]:
        if data[name]['source']!=sig:
            raise ValueError('Source drift in '+name)
    for mode in ARMS:
        ref=first['modes'][mode]
        diag=first['diagnosis']['modes'][mode]
        tree=diag['failures']
        if (diag['score']!=ref['scores']['baseline'] or
            tree['display_angle_larger']+tree['display_length_larger']!=tree['long_same'] or
            tree['long_same']+tree['short']+tree['transfer']!=tree['xy_only']):
            raise ValueError('Failure decomposition')
        for name in ('evaluation','followup','guard','paired'):
            log=data[name]['modes'][mode]
            for k,size in [('scores',691),('hands',260)]:
                check(log[k],size)
                if log[k]['baseline']!=ref[k]['baseline']:
                    raise ValueError('Different comparison')
            if log['motion']['baseline']!=ref['motion']['baseline']:
                raise ValueError('Reference activity')
            for k,s in log['motion'].items():
                if (s['ticks']!=56533 or s['reverse']>s['pairs'] or s['reverse_2s']>s['pairs_2s']
                        or log['scores'][k]['changes']!=98):
                    raise ValueError('Partial measurement')
    ver=data['verified']
    if ver['score_mismatches'] or ver['ticks']!=5040 or ver['worst_m']>1.e-5 or ver['changed']==0:
        raise ValueError('Shape replay')
    online=data['stream']
    pair=data['paired']['modes']['full']
    if (online['ticks']!=56533 or online['worst']>1.e-5 or online['walks']!=63 or
        online['motion']!=pair['motion']['linear'] or online['scores']!=pair['scores']['linear']):
        raise ValueError('Stable replay')
    total=data['overlap']['total']
    if (total['n']!=691 or total['missed_on_all']!=data['sources']['counts']['n'] or
        total['any_xy']<total['any_mode'] or total['any_mode']<max(total[k] for k in ARMS)):
        raise ValueError('Invalid upper bound')
    data['report']=hashfile(HERE/'report.py')
    return data


def main():
    data=validate()
    dest=HERE/'metrics.json'
    dest.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    print(dest.name,hashfile(dest))


if __name__=='__main__':
    main()
