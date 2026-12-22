"""Verify the frozen comparison and export counts, scores and provenance only."""
import json
from .importer import ROOT
from .transfer_report import collect as original, HERE
from .transfer_train import hashfile


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text('utf8'))


def validate(s,base):
    if any(s[k]!=base[k] for k in ('references','floor_count','changes','missing')):
        raise ValueError('References or predicted floors changed')
    if sum(s[k] for k in ('pass5','wrong_xy_only','wrong_floor_only','wrong_both','missing'))!=s['references']:
        raise ValueError('Five-metre errors do not partition the scored markers')
    for key,radius in [('pass3','3m'),('pass5','5m')]:
        paired=s['vs_baseline'][radius]
        if s[key]!=base[key]+paired['gain']-paired['loss']:
            raise ValueError('Paired changes cannot reproduce the differences')


def collect():
    primary=original()['primary']['modes']
    ordinary=read('trust-results')
    survey=read('survey-trust-results')
    stream=read('trust-stream')
    reach=read('radio-reach')['overall']
    if reach['baseline']!=628 or reach['xy_only']!=reach['radio_was_right']+reach['no_repair_fix']:
        raise ValueError('Inconsistent display diagnostics')
    for report,field,fit,weights in ((ordinary,'training','trust-training','walking-trust'),
                                     (survey,'fit','survey-trust-fit','survey-trust')):
        info=report[field]
        if info!=read(fit) or info['hash']!=hashfile(ROOT/(weights+'.joblib')):
            raise ValueError('Incorrect confidence model')
        if info['detectors']!=hashfile(ROOT/'walking-detectors.joblib'):
            raise ValueError('Radio detector mismatch')
        if any(v!=hashfile(HERE/(k+'.py')) for k,v in report['sources'].items()):
            raise ValueError('Experiment changed, rerun before reporting')
        for mode in ('full','sparse','none'):
            test=report['modes'][mode]
            for group,subset in [('scores','all'),('hand_protocol','hand_protocol')]:
                base=primary[mode]['scores'][subset]['baseline']
                if test[group]['baseline']!=base:
                    raise ValueError('Cannot compare against a different baseline')
                for scores in test[group].values():
                    validate(scores,base)
            for name,c in test['calibration'].items():
                ref=ordinary['modes'][mode]['calibration'][name]
                keys=('n','available','correct','old_fail_radio_hit','old_hit_radio_fail')
                if c['n']!=691 or any(c[k]!=ref[k] for k in keys):
                    raise ValueError('Candidates changed')
                for key,suffix in [('available','n'),('correct','correct')]:
                    if sum(c[k+'_'+suffix] for k in ('0','0.55','0.7','0.85'))!=c[key]:
                        raise ValueError('Reliability bin total mismatch')
            check=stream[mode]
            if (check['walks'],check['ticks'])!=(5,900) or check['max_view_delta_m']>1.e-5 or check['max_buffer']>6:
                raise ValueError('Incomplete or inconsistent streaming comparison')
    return dict(credit='NIA AI Hub 71420 Eulji light sample and IPIN development walks',
                reach=reach,ordinary=ordinary,survey=survey,stream=stream,
                stream_source=hashfile(HERE/'trust_stream.py'))


if __name__=='__main__':
    dest=HERE/'trust_metrics.json'
    dest.write_text(json.dumps(collect(),indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    print('Checked',dest.name,hashfile(dest))
