"""Verify aggregate calibration and replay results without access to the sensor files."""
from collections import Counter
from field16.verify import sources
from future_risk.trees import finite
from segment_motion.verify import pair,score
from . import HERE,MODES,SITES,check,read

CUTS=('0.02','0.05','0.1','0.2','2.0')
ARMS={'primary','fixed','positive'}
LAGS=(1,2,4,8,12,20,32)


def report(key,deps):
    doc=read(key)
    check(set(deps.split())<=set(doc['source']),'Missing source for '+key)
    sources(doc,HERE)
    return doc


def validate(bank):
    check(set(bank)=={'format','variant','width','bias','trees'} and bank['format']==1
          and bank['variant']=='coast' and bank['width']==86 and finite(bank['bias'])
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
            check(type(col) is int and 0<=col<86 and finite(cut),'Invalid feature')
            for child in (left,right):
                check(type(child) is int and j<child<len(tree) and child not in used,'Invalid child')
                used.add(child)


def choose(summary):
    def key(cut):
        a=summary[cut]
        return a['pass5'],-a.get('loss',0),a['pass3'],-a['reverse'],float(cut)
    return float(max(CUTS,key=key))


def training(mode):
    need='PLAN.md model.py fit.py ../future_risk/held.json ../survey_mix/survey.json'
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
          total['eligible']==3958,'Training census')
    for site,s in stats.items():
        check(0<=s['recoverable']+s['exposed']<=s['with_options']<=s['eligible']<=s['marks']
              and s['with_options']<=s['pairs']<=14*s['with_options'],'Choice coverage')
        rows=f['folds'][site]
        base=rows['2.0']
        check(set(rows)==set(CUTS) and base['active']==base['loss']==base['gain']==0,'Holdout')
        for v in rows.values():
            check(v['marks']==s['marks'] and v['walks']==base['walks'] and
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



def parity(mode,ev):
    p=report('parity-'+mode,'stream.mjs parity.mjs parity.py engine.py')
    counts=p['counts']
    check(p['mode']==mode and all(p['source'].get(k)==v for k,v in ev['source'].items()),
          'Different streaming model')
    for a,b in [('ticks','ticks'),('walks','walks'),('valid','eligible')]:
        check(counts[a]==ev['counts'][b],'Replay coverage')
    for key in ('primary_different','fixed_different','index_diff','goal_diff','score_diff','availability_diff'):
        check(counts.get(key,0)==0,'Streaming mismatch '+key)
    for key in ('score','goal','primary','fixed'):
        check(0<=p['max_abs'][key]<=(1.e-10 if key=='score' else 1.e-6),'Excessive roundoff')


def attribution(mode,ev):
    doc=report('stages-'+mode,'stages.py result-'+mode+'.json model.py ../tracking/train.py')
    check(doc['mode']==mode and all(doc['source'].get(k)==v for k,v in ev['source'].items()),
          'Changed stream for post-hoc analysis')
    data=doc['groups']
    for tag in ('all','single','multi'):
        g=ev['groups'][tag]
        for key in ('3','5'):
            a=data[tag][key]
            check(all(type(x) is int and x>=0 for x in a.values()),'Invalid tally')
            check(a['n']==g['scores']['previous']['floor_count']==a['wrong']+a['before']
                  and a['before']==g['scores']['previous']['pass'+key]
                  and a['after']==g['scores']['primary']['pass'+key],'Stage alignment')
            check(a['wrong']==sum(a[k] for k in ('no_candidate','rank','cut','persistence','consistency','ready'))
                  and a['ready']==a['ready_not_recovered']+a['ready_recovered']
                  and a['instant_gain']==a['persistence']+a['consistency']+a['ready']
                  and a['final_gain']==a['kept_gain']+a['other_gain']
                  and a['final_loss']==a['loss_active']+a['loss_residual']+a['loss_despite_good_target'],
                  'Unaccounted decision')
            for stage,arm in [('final','primary'),('instant','instant')]:
                for field in ('gain','loss'):
                    check(a[stage+'_'+field]==g['delta'][arm][key][field],'Paired mismatch')
            if tag=='all':
                check(all(v==data['single'][key][k]+data['multi'][key][k] for k,v in a.items()),
                      'Stage subgroup mismatch')


def replay(mode,threshold):
    independent_layout=mode=='external'
    kind='phone' if mode=='phone' else 'research'
    ticks,walks=(14739,9) if independent_layout else (56533,63)
    r=report('result-'+mode,'evaluate.py engine.py fit-'+kind+'.json weights-'+kind+
             '.json ../future_risk/result-'+mode+'.json')
    c=r['counts']
    check(r['mode']==mode and r['primary']=='primary' and r['threshold']==threshold,'Wrong operating point')
    check((c['ticks'],c['walks'],c['cuts'],c['parity'])==(ticks,walks,2*walks,2048)
          and 0<=c['half']<=c['chosen']<=c['eligible']<=ticks and
          c['chosen']==sum(c['lag'+str(lag)] for lag in LAGS),'Timing and counts')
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
    sizes=({'all':607,'multi':385,'single':222,'changed':39} if independent_layout else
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
    parity(mode,r)
    attribution(mode,r)


def verify():
    thresholds={k:training(k) for k in ('research','phone')}
    for mode in MODES:
        replay(mode,thresholds['phone' if mode=='phone' else 'research'])
    print('Verified training, cross-validation, 3 development comparisons and 127805 streamed ticks.')


if __name__=='__main__':
    verify()
