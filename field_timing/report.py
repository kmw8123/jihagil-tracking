"""Verify evidence against previous scores. Publish only aggregates."""
import json
from . import evaluate,compare
from .train import read,trained,hashfile,HERE
from .audit import pm,setup


def check(stats,n):
    baseline=stats['baseline']
    for key,r in stats.items():
        if r['references']!=n or r['floor_count']!=baseline['floor_count']:
            raise ValueError('Different floor or population')
        if not 0<=r['pass3']<=r['pass5']<=r['floor_count']:
            raise ValueError('Non-nested metrics')
        if sum(r[k] for k in ('pass5','wrong_xy_only','wrong_floor_only','wrong_both','missing'))!=n:
            raise ValueError('Errors do not partition the sample')
        for distance in ('3','5'):
            v=r['vs_baseline'][distance+'m']
            if baseline['pass'+distance]+v['gain']-v['loss']!=r['pass'+distance]:
                raise ValueError('Changed paired outcomes')


def validate():
    old,_=setup()
    meta,_=trained()
    results={k:read(k) for k in ('audit','evaluation','compare','joint','check','zone-live')}
    audit,ev,alt,joint,live,zone=results.values()
    if (audit['source']!=hashfile(HERE/'audit.py') or ev['source']!=evaluate.source()
            or alt['code']!=compare.source() or ev['training']!=meta
            or joint['source']!=hashfile(HERE/'joint.py')):
        raise ValueError('Different replay sources')
    for r in (zone,live):
        if any(hashfile(HERE/(k+'.py'))!=v for k,v in r['source'].items()):
            raise ValueError('Interface drift')
    if (live['model']!=meta['weights'] or live['samples']!=10080 or live['walks']!=63
            or live['difference']>1.e-5 or live['discrepancies'] or min(live['active'].values())<=0):
        raise ValueError('Incomplete learned timing verification')
    if (zone['checked']!=56533 or zone['changed']<=0 or zone['worst']>1.e-5
            or zone['mode']!='sparse'):
        raise ValueError('Distance-rule streaming mismatch')
    for mode in pm.MODES:
        audit_mode=audit['modes'][mode]
        c=audit_mode['counts']
        if (c['still_wrong']+c['recovered']!=c['right_on_miss'] or c['still_wrong']!=sum(
                c[k] for k in ('floor','blocked','distance','confidence','partial','display'))):
            raise ValueError('Cause count mismatch')
        expected=old['modes'][mode]['scores']['route']
        check(audit_mode['scores'],691)
        for run in (ev,alt):
            mode_results=run['modes'][mode]
            base=mode_results['scores']['baseline']
            if any(base[k]!=v for k,v in expected.items() if k!='vs_baseline'):
                raise ValueError('Wrong magnetic baseline')
        if ev['modes'][mode]['scores']['fixed']!=alt['modes'][mode]['scores']['fixed']:
            raise ValueError('Application changed')
    for report in [*ev['modes'].values(),*alt['modes'].values(),joint]:
        check(report['scores'],691)
        check(report['hands'],260)
        for v in report['motion'].values():
            if v['ticks']!=56533:
                raise ValueError('Incomplete trajectory')
    for name in ('baseline','regular','fast','both'):
        if joint['scores'][name]['floor_count']!=679:
            raise ValueError('Different floor')
    return results


def main():
    results=validate()
    # Store the full comparison of each method but avoid duplicating private files.
    results['report_source']=hashfile(HERE/'report.py')
    dest=HERE/'metrics.json'
    dest.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    print(dest.name,hashfile(dest))


if __name__=='__main__':
    main()
