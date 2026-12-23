"""Standard-library verification of published counts. No access to private recordings."""
from field16.verify import check,sources
from . import HERE,MODES,SITES,RANKS,TAGS,source,read


def verify_group(g):
    n=g['n']
    check(all(type(v) is int and 0<=v<=n for v in g.values()),'Out-of-range counts')
    check(g['prior3']<=g['prior5'] and g['raw3']<=g['top1_hit'] and
          g['floor_only']+g['both']==g['floor_error'] and
          g['floor_error']+g['xy_only']+g['prior5']==n,'Prior failure partition')
    available=hits=0
    lost,empty=g['prior5'],g['no_first']
    for k in RANKS:
        prefix='top'+str(k)+'_'
        row={key[len(prefix):]:value for key,value in g.items() if key.startswith(prefix)}
        check(available<=row['available']<=g['xy_only'] and hits<=row['hit']<=n-g['floor_error']
              and row['empty']<=empty and row['lost_if_replaced']<=lost,'Candidate nesting')
        check(row['available']+row['unavailable']==g['xy_only'] and
              row['empty']<=row['unavailable'] and
              g['prior5']+row['available']-row['lost_if_replaced']==row['hit'],
              'Candidate counts')
        available,hits,lost,empty=(row[k] for k in ('available','hit','lost_if_replaced','empty'))


def verify_report(report):
    sources(report,HERE)
    check(report['source']==source() and set(report['modes'])==set(MODES),'Audit sources')
    for mode,data in report['modes'].items():
        reference=read('../motion_radius/results-'+mode)
        sources(reference,HERE.parent/'motion_radius')
        cache=read('../radius_trail/cache-'+mode)
        sources(cache,HERE.parent/'radius_trail')
        check(cache['checks']==63 and cache['ticks']==56533 and len(cache['manifest'])==64,
              'Missing cache commitment')
        values=reference['values']
        prior,raw=values['prior'],values['raw']
        rows=data['groups']
        check(set(rows)=={'all',*SITES,*TAGS} and
              data['walks']==reference['checks']==63 and data['routes']==reference['routes']==25 and
              data['ticks']==reference['stats']['prior']['ticks']==56533,'Coverage')
        all_rows=rows['all']
        check(data['gap_slots']=={'research':0,'phone':15}[mode] and
              all_rows['gap_before_valid']==0,'Suppressed candidate positions changed')
        for key,g in rows.items():
            verify_group(g)
            check(set(g)==set(all_rows),'Missing group field')
            if key=='all':
                continue
            a,b=prior['subsets'][key],raw['subsets'][key]
            check(g['n']==a['n']==b['n'] and g['prior5']==a['hit']==b['prior'] and
                  g['prior3']==a['near'] and g['raw3']==b['near'] and
                  g['top1_hit']==b['hit'] and g['top1_available']==b['gain'] and
                  g['top1_lost_if_replaced']==b['loss'],'Changed prior or first candidate '+key)
        for field,total in all_rows.items():
            for keys in (SITES,('single','multi')):
                check(sum(rows[k][field] for k in keys)==total,'Incomplete groups '+field)
            check(rows['2018'][field]+rows['2019'][field]==rows['hand_protocol'][field],
                  'Hand protocol totals')
            check(rows['change'][field]<=rows['multi'][field],'Invalid transition group')
        p=prior['scores']
        check(all_rows['n']==p['references']==691 and p['missing']==0 and
              all_rows['floor_only']==p['wrong_floor_only'] and all_rows['both']==p['wrong_both'] and
              all_rows['xy_only']==p['wrong_xy_only'] and all_rows['prior5']==p['pass5'] and
              all_rows['raw3']==raw['scores']['pass3'] and
              all_rows['no_first']==raw['scores']['missing'] and
              all_rows['top1_hit']==raw['scores']['pass5'],'Changed control')
        check([rows[k]['n'] for k in TAGS]==[216,475,98,260,20],'Changed subset denominators')


def verify():
    verify_report(read('aggregate'))
    print('Verified candidate coverage at ranks 1/3/8 for both modes, 63 walks and 691 markers.')


if __name__=='__main__':
    verify()
