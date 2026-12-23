"""Check public reports without any private trajectory or installed numerical packages."""
from field16.verify import sources
from moving_grid.verify import check_values
from . import HERE,EXTRA,SITES,MODES,check,read


def validated(name,keys):
    a=read(name)
    check(set(keys)<=set(a['source']),'Incomplete hashes')
    sources(a,HERE)
    return a


def graph():
    sites=validated('fit',['learn.py','PLAN.md','__init__.py'])['sites']
    check(set(sites)==set(SITES+EXTRA),'Sites')
    for group,n,f in ((SITES,311,80896),(EXTRA,25,29037)):
        check(sum(sites[s]['walks'] for s in group)==n and
              sum(sites[s]['frames'] for s in group)==f,'Training coverage')
    for s,row in sites.items():
        check(0<row['repeated']<=row['links']<=row['frames'] and 0<row['cells']<=row['frames']
              and len(row['weights'])==64,'Transition counts')


def reliability(scores,n):
    for key,a in scores.items():
        check(key in ('3','5') and a['n']==n and len(a['bins'])==5 and
              sum(r['correct'] for r in a['bins'])==a['correct'] and
              sum(r['n'] for r in a['bins'])==n and
              0<=a['mse']<=1 and 0<=a['flat_mse']<=1,'Probability summary')
        for i,b in enumerate(a['bins']):
            check(0<=b['correct']<=b['n'] and
                  b['n']*i/5.-1.e-6<=b['mass']<=b['n']*(i+1)/5.+1.e-6,'Probability bin')
    check(scores['3']['correct']<=scores['5']['correct'],'Radii')


def training(mode):
    doc=validated('cross-'+mode,['folds.py','filter.py','learn.py','calibration.md'])
    check(doc['mode']==mode and set(doc['sites'])==set(SITES) and
          doc['counts']==dict(walks=311,ticks=139021,marks=4032) and len(doc['index'])==64,'Cross-fit')
    for k,n in doc['counts'].items():
        check(sum(row[k] for row in doc['sites'].values())==n,'Training counts')
    meta=validated('model-'+mode,['train.py','quality.py','TRUST.md','cross-'+mode+'.json',
                                  '../passability/__init__.py'])
    check(meta['mode']==mode and len(meta['weights'])==64 and meta['estimators']==112 and
          set(meta['inputs'])=={'signal','drawing'},'Model')
    for k,r in meta['inputs'].items():
        check(r['features']==(90 if k=='signal' else 120) and set(r['folds'])==set(SITES),'Features')
        reliability(r['pooled'],3958)
        for site,q in r['folds'].items():
            n=q['5']['n']
            check(0<n<=doc['sites'][site]['marks'],'Excluded building')
            reliability(q,n)
        for radius in ('3','5'):
            pooled=r['pooled'][radius]
            folds=[v[radius] for v in r['folds'].values()]
            for col in ('n','correct'):
                check(pooled[col]==sum(q[col] for q in folds),'Building counts')
            for col in ('mse','flat_mse'):
                check(abs(pooled[col]-sum(q['n']*q[col] for q in folds)/3958)<2.e-7,'Building errors')


def comparisons(doc,pairs):
    n=607 if doc['mode']=='external' else 691
    check(set(doc['paired'])==set(pairs),'Comparator')
    for pair,q in doc['paired'].items():
        left,right=pair.split('-')
        for r in ('3','5'):
            a,b=[doc['values'][k]['scores']['pass'+r] for k in (left,right)]
            p=q[r]
            check(0<=p['loss']<=a<=n-p['gain']<=n and b-a==p['gain']-p['loss']
                  and 0<=p['better_routes']<=doc['routes']-p['worse_routes']<=doc['routes']
                  and abs(100.*(b-a)/n-p['delta_pp'])<=.000051,'Paired differences')


def validation(mode):
    ex=mode=='external'
    walks,routes,ticks,missing=(9,5,14739,13) if ex else (63,25,56533,0)
    cache=validated('stream-'+mode,['predict.py','filter.py','learn.py','fit.json'])
    check(cache['mode']==mode and cache['counts']==dict(walks=walks,ticks=ticks,missing=missing)
          and len(cache['index'])==64,'Frozen estimates')
    a=validated('results-'+mode,['evaluate.py','stream-'+mode+'.json'])
    model='research' if ex else mode
    b=validated('calibrated-'+mode,['calibrate.py','model-'+model+'.json','results-'+mode+'.json'])
    for obj in (a,b):
        check((obj['mode'],obj['walks'],obj['routes'])==(mode,walks,routes),'Group counts')
        check_values(obj['values'],obj['stats'],ex)
    prev=read('../moving_grid/after-'+mode)
    check(set(a['values'])=={'prior','graph','near','raw_graph','raw_near','support'} and
          all(a['values'][k]==prev['values'][k] for k in ('prior','support')),'Control scores')
    check(set(b['values'])=={'prior','graph','raw_graph','drawing','cautious','signal'} and
          all(b['values'][k]==a['values'][k] for k in ('prior','graph','raw_graph')),'Calibration controls')
    comparisons(a,['near-graph','raw_near-raw_graph','support-graph','raw_graph-graph'])
    comparisons(b,['graph-drawing','signal-drawing','drawing-cautious'])
    z=a['values']['raw_graph']['scores']
    check(set(b['calibration'])=={'signal','drawing'},'Confidence methods')
    for score in b['calibration'].values():
        reliability(score,z['floor_count'])
        check(score['3']['correct']==z['pass3'] and score['5']['correct']==z['pass5'],'Event coverage')


def survey(mode):
    folds=validated('four-'+mode,['coverage.py','COVERAGE.md','cross-'+mode+'.json'])
    two=read('cross-'+mode)['sites']
    check(folds['mode']==mode and set(folds['sites'])==set(SITES) and len(folds['index'])==64,'Remapping')
    for k,a in folds['sites'].items():
        c=a['folds']
        b=two[k]
        check(len(c)==4 and sum(r['excluded'] for r in c)==b['walks'] and
              sum(r['n'] for r in c)==a['initial']['n']==b['marks'] and
              sum(r['ticks'] for r in c)==b['ticks'] and
              all(r['bank']+r['excluded']==b['walks'] and len(r['weights'])==64 for r in c),
              'Survey coverage or groups')
        check(all(0<=r['within3']<=r['within5']<=r['n'] for r in [a['initial'],*c]),'Invalid coverage')
    b=validated('wider-'+mode,['four-'+mode+'.json','retrain.py','model-'+mode+'.json'])
    check(b['mode']==mode and len(b['weights'])==64 and
          b['features']==dict(four=120,isolated=80,four_isolated=80),'Retrained features')
    old=read('model-'+mode)['inputs']['drawing']['pooled']
    check(b['counts']['two']==dict(samples=3958,near=old['3']['correct'],correct=old['5']['correct'])
          and 0<=b['counts']['four']['near']<=b['counts']['four']['correct']<=b['counts']['four']['samples']==3958,
          'Retrained counts')


def wider(mode):
    key='research' if mode=='external' else mode
    a=validated('comparison-'+mode,['ablate.py','wider-'+key+'.json','calibrated-'+mode+'.json'])
    ref=read('calibrated-'+mode)
    check(a['mode']==mode and a['routes']==ref['routes'] and a['walks']==ref['walks'] and
          set(a['values'])=={'prior','drawing','four','four_isolated','isolated'}
          and all(a['values'][k]==ref['values'][k] for k in ('drawing','prior')),'Selection comparison')
    check_values(a['values'],a['stats'],mode=='external')
    comparisons(a,['drawing-four','drawing-isolated','isolated-four_isolated','four-four_isolated'])


def receiver(case):
    ref='timed' if case=='timed' else 'schedule-'+case
    a=validated('radio-'+case,['radio.py','RADIO.md','release.json','../moving_grid/'+ref+'.json'])
    b=read('../moving_grid/'+ref)
    check(a['mode']=='phone' and a['schedule']==case and (a['routes'],a['walks'])==(25,63) and
          a['samples']==b['samples'] and set(a['values'])=={'prior','recovery','graph','raw_graph','drawing','fusion'}
          and all(a['values'][k]==b['values'][k] for k in ('prior','recovery')),'Reception baseline')
    check_values(a['values'],a['stats'])
    comparisons(a,['recovery-graph','recovery-drawing','recovery-fusion'])


def portable():
    from . import digest
    report=validated('release',['portable.py','export.py','model-phone.json','model-research.json'])
    check(set(report['weights'])=={'research','phone'},'Weights')
    for key,w in report['weights'].items():
        f=HERE/('trust_'+key+'.npz')
        check(w['bytes']==f.stat().st_size and digest(f)==w['sha256'] and
              w['features']==120 and w['trees']==112 and w['nodes']==2*w['leaves']-w['trees'],'Exported weights')
    for mode in MODES:
        a=validated('parity-'+mode,['portable.py','parity.py','release.json','calibrated-'+mode+'.json'])
        result=read('calibrated-'+mode)
        check(a['scores']==result['values']['drawing']['scores'] and
              a['walks']==result['walks'] and a['windows']==5*a['walks'] and
              a['ticks']==result['stats']['drawing']['ticks'] and a['mode']==mode and
              0<=a['max_probability_difference']<1.e-10 and
              0<=a['rolling_probability_difference']<1.e-10 and 0<=a['max_axis_difference_m']<1.e-7,
              'Portable and local scoring')


def browser(mode):
    a=validated('browser-'+mode,['browser_check.py','mobile.mjs','node_replay.mjs','release.json',
                                  'bundle.py','calibrated-'+mode+'.json'])
    ref=read('calibrated-'+mode)
    t=a['playback']
    check(a['mode']==mode and a['routes']==ref['routes'] and a['walks']==t['walks']==ref['walks']
          and set(a['values'])=={'prior','reference','browser'} and
          a['values']['reference']==ref['values']['drawing'] and
          a['values']['prior']==ref['values']['prior'],'Browser controls')
    check_values(a['values'],a['stats'],mode=='external')
    comparisons(a,['reference-browser'])
    motion=a['stats']['browser']
    check(t['valid']==t['ticks']-motion['missing'] and t['ticks']==motion['ticks'] and
          0<=t['over_mm']<=t['valid'] and 0<=t['different_scores']<=t['valid'] and
          0<=t['max_m'] and 0<=t['peak_score_difference']<=1 and
          0<=t['ms']['50']<=t['ms']['95']<=t['ms']['99']<=t['ms']['100'],'JS counters')
    for radius in ('3','5'):
        p=a['paired']['reference-browser'][radius]
        check(t['flips'][radius]==p['gain']+p['loss'],'Browser flips')


def drawings():
    d=read('../passability/aggregate')
    sources(d,HERE.parent/'passability')
    check(d['step_m']==.25 and d['margin_m']==.70 and set(d['modes'])=={'research','phone'},'Drawing setup')
    for mode,v in d['modes'].items():
        a=v['all']
        b=read('../moving_grid/results-'+mode)['values']
        check(set(v)==set(SITES)|{'all'} and a['reference']['n']==691 and a['reference']['valid']==598,
              'Floor plan coverage')
        for method in ('prior','support','raw'):
            m=a[method+'_marks']
            t=a[method+'_time']
            check(t['ticks']==56533 and t['walks']==63 and t['intervals']==56470
                  and 0<=t['flagged']<=t['valid']<=56470 and m['n']==691 and
                  (m['hit3'],m['hit'])==(b[method]['scores']['pass3'],b[method]['scores']['pass5']),
                  'Drawing score')
            for period in ('last','past4'):
                for item in ('n','hit','wrong_floor','wrong_xy'):
                    count=sum(m[period+'_'+prefix+'_'+item] for prefix in ('unknown','flagged','clear'))
                    expected=dict(n=691,hit=m['hit'],wrong_floor=691-m['floor'],wrong_xy=m['floor']-m['hit'])
                    check(count==expected[item],'Error accounting')


def streaming(case):
    base=read('radio-'+case)
    live=validated('live-'+case,['live.py','live_check.py','LIVE.md','evaluate.py',
                                  '../passability/__init__.py','radio-'+case+'.json'])
    def match(result,names,comparators):
        check((result['mode'],result['schedule'],result['walks'],result['routes'])==('phone',case,63,25)
              and set(result['values'])==set(names)
              and all(result['values'][k]==base['values'][k] and result['stats'][k]==base['stats'][k]
                      for k in set(names)&set(base['values'])),'Stream control mismatch')
        check_values(result['values'],result['stats'])
        comparisons(result,comparators)
    match(live,['prior','recovery','fusion','adaptive'],['recovery-adaptive','fusion-adaptive'])
    check(live['samples']==base['samples'] and
          (len(live['clock'])==64 if case=='timed' else live['clock'] is None),'Stream inputs')
    if case=='off':
        return
    level=validated('level-'+case,['level.py','level_check.py','LEVEL.md','../motion_radius/learn.py',
                                   '../signal_sequence/history.py','live_check.py','radio-'+case+'.json'])
    match(level,['prior','fusion','restarted'],['fusion-restarted'])
    w=level['samples']
    check(level['clock']==live['clock'] and w['walks']==63 and w['ticks']==56533 and
          0<=w['affected_walks']<=w['walks'] and
          0<=w['old_only']<=w['affected']<=w['windows']<=min(w['ticks'],w['transitions']*29),
          'Excess previous-floor history')


def verify():
    graph()
    for mode in MODES:
        if mode!='external':
            training(mode)
        validation(mode)
    portable()
    drawings()
    for mode in MODES:
        if mode!='external':
            survey(mode)
        wider(mode)
        browser(mode)
    for case in ('off','timed','full'):
        receiver(case)
        streaming(case)
    print('Checked 8 training graphs, 2/4 route folds, 3 radio schedules, 691 and 607 development marks.')


if __name__=='__main__':
    verify()
