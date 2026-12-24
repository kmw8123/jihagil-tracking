"""Verify aggregate calibration and replay results without access to the sensor files."""
from collections import Counter
from field16.verify import sources
from future_risk.trees import finite
from segment_motion.verify import pair,score
from . import HERE,MODES,SITES,check,read

CUTS=('0.02','0.05','0.1','0.2','2.0')
ARMS={'primary','fixed','positive'}


def report(key,deps):
    doc=read(key)
    check(set(deps.split())<=set(doc['source']),'Missing source for '+key)
    sources(doc,HERE)
    return doc


def validate(bank):
    check(set(bank)=={'format','variant','width','bias','trees'} and bank['format']==1
          and bank['variant']=='magnetic_path' and bank['width']==92 and finite(bank['bias'])
          and len(bank['trees'])==80,'Invalid bank')
    for tree in bank['trees']:
        check(1<=len(tree)<=19,'Invalid tree length')
        used={0}
        for j,node in enumerate(tree):
            check(j in used,'Unreachable node')
            if finite(node):
                continue
            check(type(node) is list and len(node)==4,'Invalid branch')
            col,cut,left,right=node
            check(type(col) is int and 0<=col<92 and finite(cut),'Invalid feature')
            for child in (left,right):
                check(type(child) is int and j<child<len(tree) and child not in used,'Invalid child')
                used.add(child)


def choose(summary):
    def key(cut):
        a=summary[cut]
        return a['pass5'],-a.get('loss',0),a['pass3'],-a['reverse'],float(cut)
    return float(max(CUTS,key=key))


def training(mode):
    need='PLAN.md field.py model.py fit.py ../future_risk/held.json ../survey_mix/survey.json'
    w=report('weights-'+mode,need)
    f=report('fit-'+mode,need+' weights-'+mode+'.json')
    validate(w['model'])
    sums=f['summary']
    check(w['mode']==f['mode']==mode and set(sums)==set(CUTS) and
          w['threshold']==f['threshold']==choose(sums) and 0<=f['max_abs']<1.e-12,'Calibration')
    stats=f['sites']
    total=f['total']
    check(set(SITES)==set(stats)==set(f['folds']) and
          sum(map(Counter,stats.values()),Counter())==total and total['marks']==4032 and
          total['eligible']==3958 and total['folds']==20 and total['walks']==311,'Training census')
    for site,s in stats.items():
        check(0<=s['usable']<=s['eligible']<=s['marks'] and s['folds']==4
              and s['usable']<=s['pairs']<=12*s['usable'] and s['options']<=4*s['ticks'],'Choice coverage')
        rows=f['folds'][site]
        base=rows['2.0']
        check(set(rows)==set(CUTS) and base['active']==base['loss']==base['gain']==0,'Holdout')
        for v in rows.values():
            check(v['marks']==s['marks'] and v['walks']==base['walks']==s['walks'] and
                  0<=v['pass3']<=v['pass5']<=v['marks'] and
                  0<=v['loss']<=base['pass5']==v['pass5']-v['gain']+v['loss']<=v['marks']-v['gain'],
                  'Per-building gain and loss')
    ref=read('../future_risk/held')['total'][mode]
    for cut,pooled in sums.items():
        full=Counter()
        for site in SITES:
            full.update(f['folds'][site][cut])
        check(full==Counter(pooled) and full['walks']==311 and full['marks']==4032,'Fold sums')
    check(all(sums['2.0'][k]==ref[k] for k in ('pass3','pass5','marks')),'Previous training result')
    return f['threshold']


def diagnosis(mode,r):
    hist=read('../coast_choice/stages-'+mode)['groups']
    data=r['diagnosis']
    check(set(data)=={'all','multi','single'},'Missing groups')
    for tag,g in data.items():
        rows=r['groups'][tag]
        for key in ('3','5'):
            a=g[key]
            ref=hist[tag][key]
            check(all(type(x) is int and 0<=x<=a['n'] for x in a.values()),'Negative count')
            check(a['n']==rows['scores']['previous']['references'] and
                  a['same']==rows['scores']['previous']['floor_count'],'Denominator')
            for name,arm in [('before','previous'),('after','primary'),('instant','instant')]:
                check(a[name]==rows['scores'][arm]['pass'+key],'Screen')
            for name,arm in [('', 'primary'),('instant_', 'instant')]:
                check(all(a[name+k]==rows['delta'][arm][key][k] for k in ('gain','loss')),'Gains')
            check(a['gain']==a['kept_gain']+a['other_gain'] and a['kept_gain']<=a['instant_gain']
                  and a['reverse_only']<=a['possible'] and a['exposed']<=a['before']
                  and a['new_beyond14']<=a['new_only']<=a['possible']
                  and a['possible']-a['new_only']==a['coast_possible']-a['coast_only']>=0
                  and a['coast_possible']<=a['previous14']==ref['wrong']-ref['no_candidate']
                  and a['previous14']+a['new_beyond14']+a['neither']==ref['wrong']==a['same']-a['before'],
                  'Coverage')
            if tag=='all':
                check(all(v==data['single'][key][k]+data['multi'][key][k] for k,v in a.items()),
                      'Subgroup sum')


def verify_followup(mode,main):
    for name,arms,files in (
        ('steady',{'primary','relative','smooth_relative','smooth_previous'},'steady.py SMOOTH.md'),
        ('controls',{'forward','shuffled'},'controls.py CONTROLS.md')):
        r=report(name+'-'+mode,files+' result-'+mode+'.json')
        check(r['mode']==mode and r['threshold']==main['threshold'] and
              all(r['source'].get(k)==v for k,v in main['source'].items()),'Different model')
        check(set(r['motion'])==arms|{'previous'} and r['motion']['previous']==main['motion']['previous']
              and set(r['groups'])==set(main['groups']),'Different coverage')
        for a in r['motion'].values():
            check(a['ticks']==main['counts']['ticks'] and a['missing']==main['motion']['previous']['missing']
                  and 0<=a['reverse']<=a['ticks'] and 0<=a['reverse_2s']<=a['ticks'],'Motion counters')
        if name=='steady':
            check(r['counts']==main['counts'] and r['motion']['primary']==main['motion']['primary'],
                  'Changed target')
            arms=arms|{'instant'}
        else:
            check(r['checks']==main['counts']['cuts'] and set(r['sites'])==set(main['survey']),'Control sites')
            for site,v in r['sites'].items():
                m=main['survey'][site]
                check(v['walks']==m['walks'] and v['forward']==m['forward']
                      and v['total']==m['backward']+m['forward'] and 0<v['changed']<=v['total'],
                      'Control index')
        for key,g in r['groups'].items():
            prev=main['groups'][key]
            check(set(g['scores'])==arms|{'previous'} and set(g['delta'])==arms
                  and g['routes']==prev['routes'],'Arms changed')
            base=prev['scores']['previous']
            for arm,a in g['scores'].items():
                score(a,base['references'])
                check(a['floor_count']==base['floor_count'] and a['missing']==base['missing'],'Changed floor')
                if arm in prev['scores']:
                    check(a==prev['scores'][arm],'Different reference')
                if arm!='previous':
                    pair(g['delta'][arm],base,a)
                if key=='all':
                    for k in ('floor_count','missing','pass3','pass5'):
                        check(a[k]==sum(r['groups'][q]['scores'][arm][k] for q in ('multi','single')),
                              'Subset mismatch')


def verify_grid(mode,primary):
    report0=report('grid-'+mode,'GRID.md grid.py steady.py steady-'+mode+
                   '.json ../moving_grid/results-'+mode+'.json ../moving_grid/decision.py')
    steady=read('steady-'+mode)
    old=read('../moving_grid/results-'+mode)
    check(report0['mode']==mode and report0['checks']==63 and report0['threshold']==steady['threshold']
          and all(report0['source'].get(k)==v for k,v in primary['source'].items()),'Grid inputs')
    check(set(report0['groups'])==set(primary['groups']) and
          report0['groups']['all']['scores']['support']==old['values']['support']['scores']
          and all(old['stats']['support'][k]==v for k,v in report0['motion']['support'].items()),
          'Grid reference')
    arms={'previous','support','relative','midpoint','grid_start'}
    check(set(report0['motion'])==arms and set(report0['joint'])=={'all','multi','single'},'Grid comparison')
    for arm,v in report0['motion'].items():
        check(v['ticks']==56533 and v['missing']==0 and 0<=v['reverse']<=56533,'Grid motion')
    for group,g in report0['groups'].items():
        a=g['scores']
        old=steady['groups'][group]
        check(set(a)==arms and set(g['delta'])==arms-{'previous'} and g['routes']==old['routes']
              and all(a[k]==old['scores'][k] for k in ('relative','previous')),'Grid control')
        for name,s in a.items():
            score(s,a['previous']['references'])
            check(s['floor_count']==a['previous']['floor_count'] and s['missing']==0,'Grid coverage')
            if name!='previous':
                pair(g['delta'][name],a['previous'],s)
        if group in report0['joint']:
            joint=report0['joint'][group]
            check(set(joint['vs_support'])==arms-{'support'},'Missing alternative')
            for name,d in joint['vs_support'].items():
                pair(d,a['support'],a[name])
            for k in ('3','5'):
                q=joint['cross'][k]
                check(min(q.values())>=0 and sum(q.values())==a['previous']['references'] and
                      all(q['both']+q[method+'_only']==a[method]['pass'+k]
                          for method in ('support','relative')),'Grid intersection')


def replay(mode,threshold):
    extra=mode=='external'
    kind='phone' if mode=='phone' else 'research'
    ticks,walks=(14739,9) if extra else (56533,63)
    r=report('result-'+mode,'evaluate.py diagnose.py field.py fit-'+kind+'.json weights-'+kind+
             '.json ../future_risk/result-'+mode+'.json')
    c=r['counts']
    check(r['mode']==mode and r['primary']=='primary' and r['threshold']==threshold,'Wrong operating point')
    check((c['ticks'],c['walks'],c['cuts'])==(ticks,walks,2*walks) and
          0<=c['backward']<=c['chosen']<=c['eligible']<=ticks
          and c['eligible']<=c['options']<=4*c['eligible'],'Timing and counts')
    check(set(r['survey'])==(set(('CAR','UJITI','UJIUB')) if extra else set(SITES)) and
          sum(q['walks'] for q in r['survey'].values())==(25 if extra else 311),'Survey coverage')
    active=r['activity']
    check(set(active)==ARMS and 0<=active['primary']<=c['chosen'] and
          0<=active['fixed']<=active['positive']<=c['eligible'] and active['primary']<=active['positive'],
          'Invalid activity')
    prev=read('../future_risk/result-'+mode)
    check(set(r['motion'])==ARMS|{'previous'} and r['motion']['previous']==prev['motion']['previous'],
          'Changed baseline')
    for a in r['motion'].values():
        check(a['ticks']==ticks and a['missing']==r['motion']['previous']['missing'] and
              0<=a['reverse']<=ticks and 0<=a['reverse_2s']<=ticks,'Motion log')
    groups=r['groups']
    sizes=({'all':607,'multi':385,'single':222,'changed':39} if extra else
           {'all':691,'multi':475,'single':216,'changed':98,'hand_protocol':260})
    check(set(groups)==set(sizes),'Missing subgroup')
    for tag,g in groups.items():
        b=g['scores']['previous']
        if tag in prev['groups']:
            control=prev['groups'][tag]
            check(b==control['scores']['previous'] and control['routes']==g['routes'],'Reference changed')
        check(set(g['delta'])==ARMS|{'instant'} and set(g['scores'])==set(g['delta'])|{'previous'}
              and 0<g['routes']<=groups['all']['routes'],'Comparison groups')
        for name,s in g['scores'].items():
            score(s,sizes[tag])
            check(all(b[k]==s[k] for k in ('floor_count','missing','level_changes')),'Floor state changed')
            if name!='previous':
                pair(g['delta'][name],b,s)
            if tag=='all':
                for k in ('floor_count','missing','pass5','pass3','level_changes'):
                    check(s[k]==sum(groups[t]['scores'][name][k] for t in ('single','multi')),'Partition')
                check(groups['changed']['scores'][name]['pass5']==s['changes_joint'],'Transition marks')
    diagnosis(mode,r)
    verify_followup(mode,r)
    if not extra:
        verify_grid(mode,r)


def verify():
    thresholds={k:training(k) for k in ('research','phone')}
    for mode in MODES:
        replay(mode,thresholds['phone' if mode=='phone' else 'research'])
    print('Verified training, cross-validation, 3 magnetic replays, matched candidates and screen stability.')


if __name__=='__main__':
    verify()
