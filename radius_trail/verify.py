"""Public checks for candidate training, paired comparisons and live streaming parity."""
from field16.verify import sources,check
from . import HERE,MODES,SITES,read

SERIES=('prior','smooth_only','support','learned','direct')
EXTRA=('limit','motion','combined')
SIZE={'single':216,'multi':475,'hand_protocol':260,'negative':20,'change':98,
      '2018':177,'2019':83,'2020':99,'2022':288,'2025':44}


def fitted(mode,folds,fit):
    for doc in (folds,fit):
        sources(doc,HERE)
    check(folds['mode']==mode and set(folds['sites'])==set(SITES) and folds['epochs']==24,
          'Training metadata')
    check({'history.py','train.py','folds-'+mode+'.json','PLAN.md'}<=set(fit['source'])
          and fit['features']==51 and len(fit['weights'])==64,'Incomplete fit')
    marks=walks=0
    for site,n in zip(SITES,[22,50,78,89,72]):
        pair=folds['sites'][site]
        check(len(pair)==2 and sum(x['ref'] for x in pair)==n,'Route split')
        for g in pair:
            q=g['query']
            check(g['ref']+q['walks']==n and 0<g['used']<=g['ref'] and
                  0<q['marks']<=q['frames'] and 0<=q['missing']<=q['frames'] and
                  g['frames']>=g['classes']>0 and len(g['weights'])==len(g['manifest'])==64,
                  'Fold coverage')
            walks+=q['walks']
            marks+=q['marks']
    t=fit['counts']
    check(walks==t['walks']==311 and marks==t['marks']==4032 and
          0<t['prior']<=t['valid']-t['available']<=t['valid']<=marks and
          t['valid']<=t['examples']<=t['valid']*13,'Training coverage')


def paired(left,right,report):
    for r in ('3','5'):
        a,b=left['scores']['pass'+r],right['scores']['pass'+r]
        d=report[r]
        check(a+d['gain']-d['loss']==b and 0<=d['loss']<=a<=691-d['gain']<=691 and
              d['delta_pp']==round(100*(b-a)/691,4) and
              0<=d['better_routes']<=25-d['worse_routes']<=25 and
              -100<=d['resample_pp'][0]<=d['resample_pp'][1]<=100,'Paired difference')


def scores(prior,row):
    s=row['scores']
    check(s['references']==691 and s['missing']==s['no_fix']==0 and
          s['floor_count']==prior['scores']['floor_count'] and
          0<=s['pass3']<=s['pass5']==s['joint']<=s['floor_count']<=691 and
          s['joint_pct']==round(100*s['pass5']/691,2) and
          s['joint_3m_pct']==round(100*s['pass3']/691,2) and
          s['pass5']+s['wrong_xy_only']==s['floor_count'] and
          s['floor_count']+s['wrong_floor_only']+s['wrong_both']==691,'Joint performance')
    subsets=row['subsets']
    check(set(subsets)==set(SIZE) and subsets['change']['hit']==s['changes_joint'],'Coverage')
    for g,n in SIZE.items():
        a=subsets[g]
        p=prior['subsets'][g]
        check(a['n']==n and a['prior']==p['hit'] and a['floor']==p['floor'] and
              0<=a['near']<=a['hit']<=a['floor']<=n and
              a['prior']+a['gain']-a['loss']==a['hit'] and
              0<=a['loss']<=a['prior']<=n-a['gain']<=n,'Subset '+g)
    for partition in (SITES,('single','multi')):
        for k,v in dict(n=691,hit=s['pass5'],near=s['pass3'],floor=s['floor_count'],
                        gain=row['paired']['5']['gain'],loss=row['paired']['5']['loss']).items():
            check(sum(subsets[g][k] for g in partition)==v,'Partition '+k)
    paired(prior,row,row['paired'])


def report(mode,r,extra):
    ref=read('../motion_radius/results-'+mode)
    for doc,names in ((r,SERIES),(extra,EXTRA)):
        sources(doc,HERE)
        check(doc['mode']==mode and doc['checks']==63 and doc['routes']==25 and
              set(doc['values'])==set(names) and set(doc['stats'])==set(names)-{'direct'}
              and {'display.py','evaluate.py','cache-'+mode+'.json','fit-'+mode+'.json'}
              <=set(doc['source']),'Coverage or provenance')
        for name,row in doc['values'].items():
            scores(r['values']['prior'],row)
            if name=='direct':
                continue
            s=doc['stats'][name]
            check(s['ticks']==56533 and s['missing']==0 and
                  0<=s['reverse']<=56533 and 0<=s['reverse_2s']<=56533,'Motion')
            if name in ('learned','support'):
                check(sum(s[k] for k in ('kept','current','past'))==56533 and
                      min(s[k] for k in ('kept','current','past'))>=0,'Choices')
    prior=r['values']['prior']['scores']
    check(prior==ref['values']['prior']['scores'] and
          0<extra['direct_excess']<=56533-63 and
          {'FOLLOW.md','follow.py','results-'+mode+'.json'}<=set(extra['source']),'Reference')
    for name in ('smooth_only','support','direct'):
        paired(r['values'][name],r['values']['learned'],r['contrasts'][name])
    for row in extra['values'].values():
        for name in ('learned','support','direct'):
            paired(r['values'][name],row,row['versus'][name])
    b=r['bounds']
    audit=read('../radius_audit/aggregate')['modes'][mode]['groups']['all']
    check(b['base']==prior['pass5'] and b['raw_add']==audit['top8_available'] and
          b['wrong_floor']==691-prior['floor_count'] and
          all(0<=n<=691 for n in b.values()) and
          b['base']+b['aligned_add']+b['past_only']==b['all_candidates']==
          b['base']+b['raw_add']+b['gained_over_raw']-b['lost_from_raw'] and
          b['all_candidates']+b['missed']==prior['floor_count'],'Candidate audit')


def steady_check(mode):
    data=read('steady-'+mode)
    sources(data,HERE)
    ref=read('results-'+mode)['values']|read('follow-'+mode)['values']
    mapping={'base_filter':'prior','learned_filter':'learned','combined_filter':'combined'}
    check(data['mode']==mode and data['checks']==63 and data['routes']==25 and
          set(data['values'])==set(mapping)|set(mapping.values()) and
          {'steady.py','STEADY.md','follow-'+mode+'.json'}<=set(data['source']),'Damping')
    for k,entry in data['values'].items():
        s=entry['scores']
        t=entry['motion']
        check(s['references']==691 and s['missing']==t['missing']==0 and t['ticks']==56533 and
              0<=s['pass3']<=s['pass5']==entry['single']+entry['multi']<=s['floor_count'] and
              s['floor_count']==ref['prior']['scores']['floor_count'] and
              0<=entry['median_step_disagreement_m']<=entry['p90_step_disagreement_m'],
              'Smoothed metrics')
        if k not in mapping:
            check(s==ref[k]['scores'],'Changed control')
        paired(ref['prior'],entry,entry['paired'])
        paired(ref[mapping.get(k,k)],entry,entry['versus'])


def arrival_check(fit,results):
    sources(fit,HERE)
    sources(results,HERE)
    check(fit['walks']==89 and fit['absent']==42 and fit['marks']==1249 and
          fit['samples']==dict(n=55,positive=27,features=93) and
          len(fit['weights'])==64 and 'landing.py' in fit['source'] and
          {'arrival.py','landing-fit.json'}<=set(results['source']),'Arrival training')
    check(results['trials']==dict(walks=63,active=12,frames=56533,applied=15101) and
          results['routes']==25,'Floor subgroup')
    counts=fit['counts']
    check(len(counts)==len(fit['policies'])==13 and
          all(c['correct']==counts[0]['correct']+c['fixed']-c['lost'] for c in counts),
          'Inconsistent training gains')
    def key(i):
        c=counts[i]
        return (c['correct']-.35*c['lost']-.035*max(0,c['switches']-counts[0]['switches']),
                -c['lost'],-c['switches'],-i)
    check(max(range(len(counts)),key=key)==fit['chosen'],'Training decision')
    original=read('results-phone')['values']
    values=results['values']
    check(set(values)=={k+suffix for k in ('prior','support') for suffix in ('','_level','_joint')},
          'Arrival comparisons')
    for name,r in values.items():
        root=name.split('_')[0]
        check(values[root]['scores']==original[root]['scores'],'Frozen baseline')
        floor_metrics(r,values[root])
        check(r['scores']['floor_count']==values['prior']['scores']['floor_count']
              if name==root else r['scores']['floor_count']==values['prior_level']['scores']['floor_count'],
              'Different floor gate')


def floor_metrics(r,base):
    s=r['scores']
    g=r['subsets']
    check(s['references']==691 and s['missing']==0 and 0<=s['pass3']<=s['pass5']<=s['floor_count']
          and s['joint_pct']==round(s['pass5']*100/691,2),'Floor comparison totals')
    for label,n in (('change',32),('same',112),('active',144),('other',547)):
        a=g[label]
        b=base['subsets'][label]
        check(a['n']==n and 0<=a['pass3']<=a['pass5']<=a['floor']<=n and
              b['floor']+a['floor_gain']-a['floor_loss']==a['floor'] and
              b['pass5']+a['gain']-a['loss']==a['pass5'] and
              0<=a['wrong_both']<=n-a['floor'],'Subgroup totals')
    for key,value in g['active'].items():
        check(value==g['change'][key]+g['same'][key],'Active partition')
    for key,c in [('floor','floor_count'),('pass3','pass3'),('pass5','pass5'),('wrong_both','wrong_both')]:
        check(g['active'][key]+g['other'][key]==s[c],'Aggregate partition')
    check(g['other']==base['subsets']['other'],'Changed unrelated screen')
    paired(base,r,r['paired'])


def flight_check(fit,r):
    sources(fit,HERE)
    sources(r,HERE)
    counts=fit['scores']
    def key(i):
        c=counts[i]
        return (c['correct']-.5*max(0,c['switches']-counts[0]['switches']),-c['lost'],-c['switches'])
    check(fit['samples']==dict(episodes=114,positive=84,frames=1658,features=93) and
          len(fit['weights'])==64 and len(counts)==len(fit['cuts'])==7 and
          fit['chosen']==max(range(len(counts)),key=key) and
          r['policy']==fit['cuts'][fit['chosen']] and
          r['diagnostic']==fit['cuts'][max(range(1,len(counts)),key=key)],'Event selection')
    check(r['walks']==63 and r['active']==12 and r['frames']==15101 and r['routes']==25 and
          {'recheck.py','flight-fit.json'}<=set(r['source']),'Recheck sources')
    previous=read('arrival')['values']
    values=r['values']
    check(values['prior']==previous['prior'] and values['prior_joint']==previous['prior_joint'] and
          set(values)=={'prior','prior_joint','flight_level','flight_joint','diagnostic'},'Flight controls')
    for k,v in values.items():
        floor_metrics(v,values['prior'])
        t=r['stats'][k]
        check(t['switches']==v['switches'] and 0<=t['moved_marks']<=t['moved_ticks']<=15101 and
              0<=t['altered_marks']<=t['altered_ticks']<=15101,'Flight updates')
    if r['policy']>1.:
        check(values['flight_joint']==values['flight_level']==values['prior'],'Must bypass')


def verify():
    arrival_check(read('landing-fit'),read('arrival'))
    flight_check(read('flight-fit'),read('recheck'))
    for mode in MODES:
        steady_check(mode)
        fitted(mode,read('folds-'+mode),read('fit-'+mode))
        report(mode,read('results-'+mode),read('follow-'+mode))
        live=read('live-'+mode)
        sources(live,HERE)
        q=[live['ranker_ms'][str(k)] for k in (50,95,99,100)]
        check(live['mode']==mode and live['checks']==63 and live['ticks']==56533 and
              live['rank_mismatches']==0 and 0<=live['max_error_m']<1.e-7 and
              q==sorted(q) and q[0]>0 and {'live.py','display.py','fit-'+mode+'.json'}
              <=set(live['source']),'Streaming parity')
    print('Checked 311 training walks, 63 development walks, 691 post-start marks and two live replays.')


if __name__=='__main__':
    verify()
