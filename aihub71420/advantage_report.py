"""Validate paired results and export aggregate statistics only."""
from pathlib import Path
import json
from .timing import read,hashfile
from .advantage_train import HERE,MODEL,source
from .advantage_eval import POLICIES


def metrics():
    main=read('advantage-eval')
    train=main['training']
    follow=read('advantage-brake')
    live=read('advantage-live')
    if (source()!=train['source'] or live['script']!=hashfile(HERE/'live_check.py')
            or live['live']!=hashfile(HERE/'live_advantage.py')
            or not hashfile(MODEL)==follow['weights']==train['weights']==live['weights']):
        raise ValueError('Version mismatch')
    if (live['frames']!=64*live['walks'] or live['walks']!=63 or
            live['maximum_abs_difference']>1.e-6):
        raise ValueError('Streaming mismatch')
    for name,h in {**main['source'],**follow['methods']}.items():
        if h!=hashfile(HERE/(name+'.py')):
            raise ValueError('Unexpected evaluation source')
    main['source'].update(follow['methods'])
    main['source']['advantage_report']=hashfile(Path(__file__))
    main['live']=live
    for mode,v in main['modes'].items():
        after=follow['modes'][mode]
        for item in ('scores','hand_protocol'):
            for name in ('baseline','balanced','glide'):
                if v[item][name]!=after[item][name]:
                    raise ValueError('Changed control path')
            v[item]['brake']=after[item]['brake']
            ref=v[item]['baseline']
            for key in (*POLICIES,'glide','brake'):
                a=v[item][key]
                if a['floor_count']!=ref['floor_count'] or a['references']!=ref['references']:
                    raise ValueError('Reference set changed')
                for dist in ('3','5'):
                    d=a['vs_baseline'][dist+'m']
                    if a['pass'+dist]!=ref['pass'+dist]+d['gain']-d['loss']:
                        raise ValueError('Paired change mismatch')
                if a['pass5']+sum(a[n] for n in ['wrong_floor_only','wrong_xy_only',
                                                   'wrong_both','missing'])!=a['references']:
                    raise ValueError('Missing error group')
        for name,c in after['motion'].items():
            if any(c[k]!=n for k,n in v['motion'].get(name,{}).items()):
                raise ValueError('Different smoothness counts')
            v['motion'][name]=c
        if any(c['ticks']!=56533 or (mode!='full' and c['changed']) for c in v['motion'].values()):
            raise ValueError('Frame count or masked input issue')
        d=main['diagnostics'][mode]
        if d['late']+d['target_missed']!=d['xy_only'] or d['joint']+d['wrong_floor']+d['xy_only']!=691:
            raise ValueError('Diagnostic mismatch')
    return main


if __name__=='__main__':
    out=metrics()
    dst=HERE/'advantage_metrics.json'
    dst.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    print(dst.name,hashfile(dst))
