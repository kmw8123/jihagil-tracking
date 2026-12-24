"""Offline shape, source and independent pressure-availability totals."""
from collections import Counter
from . import HERE,check,digest,read


def verify(doc):
    names=doc['source']
    check({'inputs.py','diagnostics.py','verify.py','audit.py','../tests/test_level_source.py'}
          <=set(names) and all(digest(HERE/k)==v for k,v in names.items()),'Stale sources')
    ref=read('../magnetic_fix/availability')['parts']
    c=doc['coverage']
    check((c['walks'],c['ticks'],c['marks'],c['changed'])==(12,15101,144,32),'Coverage')
    check((c['survey_links'],c['training_support'])==(13,192),'Map support')
    check(set(doc['branches'])==set(ref),'Condition set')
    for mode,row in doc['branches'].items():
        r=ref[mode]['pressure_absent']
        a=Counter(row['persistence'])
        stages=row['stages']
        check(a['errors']==stages[mode]['errors']==r['floor_error'],'Wrong branch')
        check(a['new']==a['episodes']==a['single']+a['pair']+a['longer']
              and a['errors']==a['new']+a['continued']==a['above']+a['below']
              and a['errors']==a['up']+a['down']+a['level']
              and a['next_marker_ok']+a['end_wrong']==a['episodes'],'Runs')
        error=stages['inertial']['errors']
        for key,stage in stages.items():
            if key!='inertial':
                error+=stage['lost']-stage['gained']
            check(error==stage['errors'] and 0<=stage['unresolved']<=error,'Stage reconciliation')
        check(sum(s['unresolved'] for s in stages.values())==r['floor_error'],'Error source')
        sensors=row['sensors']
        for key in ('gps_10s','usable_gps','heading','valid','radio_10s','changed'):
            check(Counter(sensors[key])+Counter(sensors[key+'_absent'])==Counter(sensors['all']),'Sensor split')
        totals=sensors['all']
        check(totals['marks']==144 and totals['pass5']==r['pass5']
              and totals['only_xy']==r['horizontal_error']
              and totals['both_wrong']+totals['only_floor']==r['floor_error'],'Matched metrics')
    for mode,groups in doc['evidence'].items():
        d=Counter(doc['branches'][mode]['persistence'])
        check(sum(row['marks'] for row in groups.values())==144 and
              groups['change_error']['marks']==d['up']+d['down'] and
              groups['level_error']['marks']==d['level'],'Link evidence')
        for sub in ('change_error','change_ok'):
            g=groups[sub]
            check(g['map_imu_consistent']<=g['map_and_imu_recent']<=g['map_to_truth']
                  <=g['map_to_truth_interval']<=g['marks'] and
                  g['imu_first']+g['imu_repeat']==g['imu_waiting'],'Map/IMU evidence')
    p=doc['paired_errors']
    check(sum(p.values())==144 and p['none_only']+p['both']==17
          and p['research_only']+p['both']==5,'Matched errors')


if __name__=='__main__':
    verify(read('results'))
    print('Verified floor-source report')
