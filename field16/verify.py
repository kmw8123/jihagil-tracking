"""Offline verification of the published aggregates. No raw paths required."""
from pathlib import Path
import json
from uah_trial.verify import check,digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def sources(record,root=HERE):
    for name,sha in record['source'].items():
        file = (root/name).resolve()
        check(file.is_relative_to(ROOT) and file.is_file() and digest(file)==sha,'Source '+name)


def verify_table(row,control,n,ticks,names):
    check(set(row['paired'])==set(names) and set(row['screens'])==set(row['scores'])==
          set(names)|{'prior'},'Missing method')
    check(row['scores']['prior']==control['scores'] and row['screens']['prior']==control['screens'],
          'Changed control')
    for name,perf in row['scores'].items():
        check(perf['floor_count']==control['scores']['floor_count'] and perf['references']==n and
              row['screens'][name]['ticks']==ticks and row['screens'][name]['missing']==0,'Clock')
        check(0<=perf['pass3']<=perf['pass5']==perf['joint']<=perf['floor_count'] and
              perf['joint_pct']==round(100*perf['pass5']/n,2),'Joint rate')
        check(perf['pass5']+perf['wrong_xy_only']==perf['floor_count'] and
              perf['wrong_both']+perf['wrong_floor_only']+perf['floor_count']+perf['missing']==n,
              'Error partition')
        if name=='prior':
            continue
        paired = row['paired'][name]
        a = paired['all']
        check(a['before']==control['scores']['pass5'] and a['after']==perf['pass5'] and a['n']==n,
              'Paired denominator')
        for key,v in paired.items():
            check(0<=v['loss']<=v['before']<=v['n'] and 0<=v['gain']<=v['n']-v['before'] and
                  v['after']==v['before']+v['gain']-v['loss'],'Counts '+key)
        namesets = [[k for k in paired if k.startswith(prefix)] for prefix in ('route_','phone_')]
        namesets.append([k for k in paired if k in ('recent','mid','stale')])
        for nameset in namesets:
            check(all(sum(paired[k][col] for k in nameset)==x for col,x in a.items()),'Partial groups')
        if 'coverage' in row:
            q = row['coverage'][name]
            check(all(q['near'][k]+q['far'][k]==x for k,x in a.items()),'Survey coverage')
            check(q['absent']['n']<=q['far']['n'],'Missing floor')


def verify():
    control = read('../outage/transition')
    audit = read('availability')
    sources(audit,ROOT)
    old = audit['markers']['older_15']
    check((old['n'],old['floor'],old['pass5'],old['gaps']['WIFI']['over_15'])==(43,43,6,43),
          'Receiver status')
    fit = read('fit')
    survey = read('survey')
    check(survey['covered']<=survey['eligible']==274 and survey['aligned']['within5']<=survey['covered']
          and survey['valid_ticks']<=survey['total_ticks']==11023,'Survey examples')
    check(set(fit['folds'])=={'1','2','4','None'},'Folds')
    for name,stats in fit['folds'].items():
        check(stats['train']==[i for i in (1,2,4) if str(i)!=name] and stats['atlas']>0,'Disjoint surveys')
        for method,width in [('field',59),('shape',11)]:
            check(stats[method]['width']==width and stats[method]['near']<stats[method]['samples'],
                  'Feature width')
    instant,history,stress,online = (read(k) for k in ('results','memory','stability','online'))
    episodes = read('episodes')
    sources(episodes)
    screen = read('screen')
    for doc in [fit,survey,instant,history,stress,online,screen]:
        sources(doc)
    base = {'full','sparse','none'}
    for group,n,ticks in [('development',314,11023),('regression',210,9438)]:
        check(set(instant[group]['modes'])==set(history[group])==base,'Missing masks')
        check(set(stress[group])==base|{'0','40','80'},'Missing interruptions')
        for method in ('field','shape'):
            a = instant[group]['retrieval'][method]['all']
            check(0<=a['top']<=a['any32']<=a['active']<=a['n']==n,'Retrieval')
        for mode,row in stress[group].items():
            ref = control[group][mode]
            verify_table(row,ref,n,ticks,['memory','stable'])
            verify_table(screen[group][mode],ref,n,ticks,['inertia','offset'])
            if mode in base:
                for method in ['prior','field']:
                    e = episodes[group][mode][method]
                    check(e['n']==n and e['new']+e['repeated']==e['misses'] and
                          e['new']==e['recovered']+e['end'] and
                          n-e['misses']==history[group][mode]['scores'][method]['pass5'],
                          'Error persistence')
                verify_table(instant[group]['modes'][mode],ref,n,ticks,['shape','field','plan'])
                verify_table(history[group][mode],ref,n,ticks,['shape','field','plan','smooth'])
                check(row['scores']['memory']==history[group][mode]['scores']['field'],'Repeat run')
    verify_table(online['report'],control['regression']['full'],210,9438,['online'])
    check(online['score_match'] and online['over_mm']==0 and online['frames']==9438 and
          online['max_m']<=.001 and online['report']['scores']['online']==
          history['regression']['full']['scores']['field'],'Streaming parity')
    check(online['rows']==fit['folds']['None']['field']['samples'] and online['trees']==66,
          'Portable weights')
    print('Verified field models, survey coverage, 6 schedules and 9,438 online updates.')


if __name__=='__main__':
    verify()
