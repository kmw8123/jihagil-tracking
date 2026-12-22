"""Export only aggregated metrics. Do not include identifiers, AP slots, scans, or weights."""
import json
from pathlib import Path
from .importer import ROOT
from .transfer_train import hashfile

HERE=Path(__file__).resolve().parent


def read(key):
    return json.loads((ROOT/('walking-'+key+'.json')).read_text('utf8'))


def collect():
    primary=read('aggregate')
    audit=read('signals')
    replay=read('context')
    landing=read('landing')
    if any(hashfile(HERE/k)!=v for k,v in primary['source_sha256'].items()):
        raise ValueError('Replay code changed')
    for item,code in [(replay,'context'),(landing,'landing')]:
        if item['source_sha256']!=hashfile(HERE/('transfer_'+code+'.py')):
            raise ValueError('Development follow-up changed')
    if primary['training']!=read('fit'):
        raise ValueError('Training and evaluation differ')
    for mode,n in [('full',628),('sparse',574),('none',556)]:
        run=primary['modes'][mode]
        if run['exposure']['walks']!=63 or run['exposure']['ticks']!=56533:
            raise ValueError('Reference walks differ')
        base=run['scores']['all']['baseline']
        if base['references']!=691 or base['pass5']!=n:
            raise ValueError('Not the same reference')
        for experiment in [replay,landing]:
            if experiment['modes'][mode]['scores']['baseline']!=base:
                raise ValueError('Follow-up on other records')
        for name,q in run['scores'].items():
            for s in q.values():
                if s['pass5']+s['wrong_xy_only']+s['wrong_floor_only']+s['wrong_both']+s['missing']!=s['references']:
                    raise ValueError('Error partition mismatch')
                if name not in ('all','hand_protocol'):
                    for k in ['vs_baseline','vs_local']:
                        s.pop(k,None)
    return dict(credit='NIA AI Hub 71420 Eulji light sample and IPIN development walks',
                primary=primary,signal_only=audit,two_scans=replay,landing=landing)


if __name__=='__main__':
    report=collect()
    export=HERE/'walking_metrics.json'
    export.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    print('Aggregate checked',export.name,hashfile(export))
