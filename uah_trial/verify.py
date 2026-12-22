"""Verify public commitments, sources, predeclared comparisons and paired totals offline."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT/'uah_trial'


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf-8'))


def digest(file):
    data = file.read_bytes()
    if file.suffix in ('.md','.json','.py'):
        data = data.replace(b'\r\n',b'\n')
    return hashlib.sha256(data).hexdigest()


def verify_freeze():
    record = read('freeze')
    lock = record['identity']
    check(lock['expected']==210 and lock['primary']=='fused' and lock['control']=='wifi','Comparison')
    for name,ref in lock['source'].items():
        file = (ROOT/name).resolve()
        check(file.is_relative_to(ROOT) and file.is_file() and digest(file)==ref, 'Source '+name)
    files = set(lock['source'])
    for key in ('model','release','score','forecast','tracker','calibration','vertical',
                'radio','odometry','plan','landings','signals','convert','survey','compare'):
        check('uah_trial/'+key+'.py' in files, 'Missing implementation')
    info = record['model']['survey']
    check(info['walks']==6 and info['markers']==320 and info['atlas_markers']==318,'Survey labels')
    check(info['levels']==[0,1,2,3] and info['wifi']==52674,'Survey channels')
    check(len(record['prefix'])==2 and all(c['methods']==10 and c['ticks']>=139
          for c in record['prefix']), 'Missing prefix checks')
    check(read('development')['scores']['wifi']==read('validation')['scores']['wifi'],'Control')
    return lock


def totals(doc,lock,test):
    count = lock['expected'] if test else 314
    groups = doc['groups']
    check(doc['walks']==(4 if test else 6),'Walk denominator')
    check(set(doc['scores'])==set(lock['methods'])==set(doc['counts']), 'Missing policies')
    routes = ('route_3','route_5') if test else ('route_1','route_2','route_4')
    expected = [128,82] if test else [132,126,56]
    check([groups[k]['n'] for k in routes]==expected,'Route pairing')
    check(groups['phone_3']['n']==groups['phone_4']['n']==count//2, 'Paired handsets')
    for method,values in doc['scores'].items():
        failures = sum(values[k] for k in ('wrong_xy_only','wrong_floor_only','wrong_both','missing'))
        check(values['references']==count==values['pass5']+failures,'Failure counts')
        check(values['pass5']+values['wrong_xy_only']==values['floor_count'],'Level decomposition')
        check(values['pass5']+values['wrong_floor_only']==values['xy_count'],'Distance decomposition')
        check(values['pass3']<=values['pass5']==values['joint'],'Success criteria')
        check(values['changes_joint']==groups['changed'][method][1] and
              values['level_changes']==groups['changed']['n'],'Level changes')
        for field,percent in (('floor_count','floor_pct'),('pass5','joint_pct'),('pass3','joint_3m_pct')):
            check(abs(100.*values[field]/count-values[percent])<=.00501, 'Rounded rate')
        for names in (routes, ('phone_3','phone_4'), ('ground','upper'), ('changed','other')):
            check(sum(groups[k]['n'] for k in names)==count, 'Group sizes')
            for i, tag in enumerate(('pass3','pass5','floor_count')):
                check(sum(groups[k][method][i] for k in names)==values[tag],'Group scores')
        for key in ('ticks','missing'):
            check(doc['counts'][method][key]==doc['counts']['wifi'][key], 'Changed availability')
    for baseline in ('wifi','map','inertial','cosine','wifi_rank'):
        for radius in ('3','5'):
            pair = doc['paired'][baseline][radius]
            base = doc['scores'][baseline]['pass'+radius]
            new = doc['scores']['fused']['pass'+radius]
            check(0<=pair['loss']<=base and 0<=pair['gain']<=count-base and
                  base+pair['gain']-pair['loss']==new,'Inconsistent paired evidence')


def sensitivity(doc,trial):
    check(doc['seal']==trial['seal'] and doc['commitment']==trial['commitment'], 'Replay origin')
    check(doc['source']==digest(HERE/'sensitivity.py'), 'Mask procedure changed')
    for key,baseline in (('full','fused'),('none','map'),('cosine','cosine')):
        check(doc['scores'][key]==trial['scores'][baseline], 'Mask control differs')
    fields = doc['groups']
    for items in (('recent_5','age_5_15','older_15'),('near_survey','far_survey'),
                  ('changed','other'),('phone_3','phone_4'),('recent_3','recent_4','stale_3','stale_4')):
        check(sum(fields[k]['n'] for k in items)==210, 'Lost references')
        for method,values in doc['scores'].items():
            check(all(0<=fields[k][method]<=fields[k]['n'] for k in items),'Group hits')
            check(sum(fields[k][method] for k in items)==values['pass5'],'Mask effect')
            check(values['references']==210 and values['floor_count']==209, 'Timing or floor differed')
    for phone in ('3','4'):
        a,b,c = (fields[k+phone] for k in ('recent_','stale_','phone_'))
        for key in c:
            check(a[key]+b[key]==c[key], 'Device and age groups')
        stats = doc['receivers'][phone]
        check(0<stats['limited']<=stats['events'], 'Impossible receiver count')


def main():
    lock = verify_freeze()
    totals(read('validation'),lock,False)
    report = read('result')
    check(report['seal']==digest(HERE/'freeze.json'),'Unexpected test protocol')
    check(report['commitment']==(HERE/'forecast.sha256').read_text('ascii').strip(),'New forecast')
    totals(report,lock,True)
    sensitivity(read('sensitivity'),report)
    print('Verified frozen sources, training data, group denominators and all 10 comparisons.')


if __name__=='__main__':
    main()
