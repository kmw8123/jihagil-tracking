"""Verify source files, training coverage and paired walking results offline."""
from field16.verify import sources,check
from . import HERE,read,SITES,MODES,VIEWS


def verify_mode(mode,training,r):
    for doc in (training,r):
        sources(doc,HERE)
    check('fit-'+mode+'.json' in r['source'] and 'predict.py' in r['source']
          and 'learn.py' in training['source'],'Provenance')
    sites=training['sites']
    check(training['mode']==mode and set(sites)==set(SITES) and
          sum(s['records'] for s in sites.values())==311 and training['epochs']==24,'Training')
    for s in sites.values():
        check(0<s['used']<=s['records'] and 0<s['classes']<=s['points']<=s['frames']
              and (s['features']==182 if mode=='phone' else s['features']>182),'Input sizes')
    ref=read('../route_transfer/combined')['modes'][mode]
    rows=r['values']
    first=rows['prior']
    check(set(rows)==set(VIEWS) and set(r['stats'])==set(VIEWS)-{'raw'}
          and first['scores']==ref['scores'] and r['checks']==63 and r['routes']==25,'Prior')
    for name,info in rows.items():
        score=info['scores']
        if name!='raw':
            m=r['stats'][name]
            check(m['ticks']==56533 and m['missing']==0 and 0<=m['updates']<=m['ticks']
                  and score['floor_count']==ref['scores']['floor_count'],'Changed floors or ticks')
        check(score['references']==691 and score['pass5']==score['joint'] and
              score['joint_pct']==round(100*score['pass5']/691,2) and
              0<=score['pass3']<=score['pass5']<=score['floor_count']<=691 and
              score['pass5']+score['wrong_xy_only']==score['floor_count'] and
              score['floor_count']+score['wrong_floor_only']+score['wrong_both']+score['missing']==691,
              'Accuracy')
        masks=info['subsets']
        for label,t in masks.items():
            check(t['prior']==first['subsets'][label]['hit'] and
                  0<=t['near']<=t['hit']<=t['n'] and
                  0<=t['loss']<=t['prior']<=t['n']-t['gain']<=t['n'] and
                  t['prior']+t['gain']-t['loss']==t['hit'],'Subset '+label)
        for label,n in (('single',216),('multi',475),('negative',20),('hand_protocol',260),('change',98)):
            check(masks[label]['n']==n,'Subset size '+label)
        check(masks['change']['hit']==score['changes_joint'],'Level changes')
        for subset in (SITES,('single','multi')):
            for k,v in [('n',691),('hit',score['pass5']),('near',score['pass3']),
                        ('loss',info['paired']['5']['loss']),('gain',info['paired']['5']['gain'])]:
                check(sum(masks[g][k] for g in subset)==v,'Sum '+k)
        for radius,key in [('3','pass3'),('5','pass5')]:
            counts=info['paired'][radius]
            check(first['scores'][key]+counts['gain']-counts['loss']==score[key] and
                  counts['better_routes']+counts['worse_routes']<=25,'Paired markers')


def verify():
    for mode in MODES:
        result=read('results-'+mode)
        verify_mode(mode,read('fit-'+mode),result)
        sm=read('smooth-'+mode)
        sources(sm,HERE)
        s=sm['scores']
        check(sm['stats']['ticks']==56533 and sm['stats']['missing']==0 and sm['checks']==63
              and s['references']==691 and s['floor_count']==result['values']['prior']['scores']['floor_count']
              and s['missing']==0 and s['joint_pct']==round(100*s['pass5']/691,2)
              and 'results-'+mode+'.json' in sm['source'],'Smoothing coverage')
        for before in ('prior','guarded'):
            for radius in ('3','5'):
                old=result['values'][before]['scores']['pass'+radius]
                p=sm['paired'][before][radius]
                check(old+p['gain']-p['loss']==s['pass'+radius]
                      and 0<=p['loss']<=old<=691-p['gain']<=691,'Smoothed paired counts')
    print('Verified ten fits and two causal comparisons at 691 measured positions on 63 walks.')


if __name__=='__main__':
    verify()
