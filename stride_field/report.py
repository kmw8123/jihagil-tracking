"""Check comparable outcomes and export aggregate results. No raw readings or IDs."""
import json
from pathlib import Path
from .records import OUT,HERE,hashfile,pm
from .train import trained
from .replay import version
from .gaps import AGE
from .merge import ARMS


def validate(result,live,fit):
    if (result['code']!=version() or result['training']!=fit
            or live['model']!=fit['model'] or live['arm']!=result['diagnostic_arm']):
        raise ValueError('Different models or source versions')
    if (live['walks']!=63 or live['frames']!=5040 or not live['changed']
            or live['differences_above_tolerance'] or not 0.<=live['worst_m']<=1.e-5):
        raise ValueError('Validate live stream')
    if any(hashfile(HERE/(key+'.py'))!=digest for key,digest in live['source'].items()):
        raise ValueError('Different streaming implementation')
    if result['gaps']['all']['n']!=sum(result['gaps'][name]['n'] for name in AGE):
        raise ValueError('Missing radio interval')
    if result['gaps']['all']['n']!=691 or result['gaps']['all']['joint']!=575:
        raise ValueError('Sparse reference points')
    if fit['input']['walks']!=311 or fit['input']['frames']!=139021:
        raise ValueError('Training set changed')
    for mode in pm.MODES:
        m=result['modes'][mode]
        scores=m['scores']
        baseline=scores['baseline']
        if baseline['pass5']!={'full':635,'sparse':575,'none':556}[mode]:
            raise ValueError('Unmatched control')
        for name in ('baseline',*ARMS):
            r=scores[name]
            if r['references']!=691 or r['floor_count']!=baseline['floor_count']:
                raise ValueError('Denominator or level changed')
            if not 0<=r['pass3']<=r['pass5']<=r['floor_count']:
                raise ValueError('Impossible success rates')
            for k in ('3','5'):
                delta=r['vs_baseline'][k+'m']
                if baseline['pass'+k]+delta['gain']-delta['loss']!=r['pass'+k]:
                    raise ValueError('Pairing changed')
            if sum(r[k] for k in ('pass5','wrong_xy_only','wrong_floor_only','wrong_both','missing'))!=691:
                raise ValueError('Lost errors')
            if m['motion'][name]['ticks']!=56533:
                raise ValueError('Incomplete motion')
        d=m['diagnostics']
        if (d['seen_pair_n']!=272 or d['new_pair_n']!=419 or d['new_location_n']!=6 or
            d['seen_pair_route']+d['new_pair_route']!=scores['route']['pass5']):
            raise ValueError('Incorrectly split pairs')
        for field in ('gain','loss'):
            k='_gains' if field=='gain' else '_losses'
            count=scores['route']['vs_baseline']['5m'][field]
            if (sum(d[a+k] for a in AGE)!=count or d['new_pair'+k]+d['seen_pair'+k]!=count):
                raise ValueError('Disjoint subsets should reproduce paired deltas')
    return dict(result,live=live,report_source=hashfile(Path(__file__)))


def main():
    fit,_=trained()
    result,live=[json.loads((OUT/(k+'.json')).read_text('utf8')) for k in ('replay','check')]
    data=validate(result,live,fit)
    dst=HERE/'metrics.json'
    dst.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    print(dst.name,hashfile(dst))


if __name__=='__main__':
    main()
