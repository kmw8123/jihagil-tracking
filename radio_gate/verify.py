"""Verify aggregate calibration and replay results without access to the sensor files."""
from collections import Counter
from field16.verify import sources
from future_risk.trees import finite
from segment_motion.verify import pair,score
from . import HERE,KINDS,SITES,check,read

CUTS=('0.0','0.02','0.05','0.1','0.2','2.0')
ARMS={'always','rule','learned','joint','fixed02'}


def report(key,deps):
    doc=read(key)
    check(set(deps.split())<=set(doc['source']),'Missing source for '+key)
    sources(doc,HERE)
    return doc


def validate(bank):
    check(set(bank)=={'format','variant','width','bias','trees'} and bank['format']==1
          and bank['variant']=='radio_gate' and bank['width']==64 and finite(bank['bias'])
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
            check(type(col) is int and 0<=col<64 and finite(cut),'Invalid feature')
            for child in (left,right):
                check(type(child) is int and j<child<len(tree) and child not in used,'Invalid child')
                used.add(child)


def training():
    docs={}
    for k in KINDS:
        d=report('train-'+k,'PLAN.md training.py ../magnetic_path/fit-'+k+'.json')
        total=Counter(d['total'])
        check(k==d['mode'] and set(d['sites'])==set(SITES) and total==sum(
              map(Counter,d['sites'].values()),Counter()),'Training coverage')
        check((total['marks'],total['walks'],total['ticks'],total['missing'])==
              (4032,311,139021,4),'Wrong training support')
        docs[k]=d
    req='PLAN.md fit.py model.py receiver.py train-phone.json train-research.json'
    bank=report('weights',req)
    validate(bank['model'])
    f=report('fit',req+' weights.json')
    check(f['max_abs']<=1.e-12 and f['threshold']==bank['threshold'],'Changed weights')
    held=read('../future_risk/held')['total']
    for k in KINDS:
        count=sum(map(Counter,f['sites'][k].values()),Counter())
        check((count['marks'],count['walks'],count['eligible'])==(4032,311,3958)
              and 0<count['examples']<=count['eligible'],'Bad calibration data')
        check(set(f['folds'][k])==set(SITES) and set(f['summary'][k])==set(CUTS),'Bad folds')
        for c in CUTS:
            total=Counter(f['summary'][k][c])
            check(total==sum((Counter(s[c]) for s in f['folds'][k].values()),Counter())
                  and total['walks']==311 and total['marks']==4032
                  and total['pass3']<=total['pass5']<=3958
                  and total['pass5']-held[k]['pass5']==total['gain']-total['loss'],'Invalid fold')
        check(all(f['summary'][k]['2.0'][q]==held[k][q] for q in ('pass3','pass5')),'Prior')
    def key(c):
        a=sum((Counter(f['summary'][k][c]) for k in KINDS),Counter())
        return a['pass5'],-a['loss'],a['pass3'],-a['reverse'],float(c)
    check(f['threshold']==float(max(CUTS,key=key)),'Threshold selection')
    return f['threshold']


def portable(threshold):
    parity=report('parity','receiver.py receiver.mjs compare.mjs')
    check(set(parity['modes'])=={'none','sparse','full'},'Missing radio state')
    for k,v in parity['modes'].items():
        check(v['walks']==63 and v['ticks']==56533 and v['different_ticks']==0
              and len(v['different'])==5 and not any(v['different'].values())
              and v['received']==read('inputs-'+k)['counts']['received'],'Radio disagreement')
    d=report('gate_check','gate_check.py model.py gate.mjs weights.json gate_compare.mjs')
    check(d['threshold']==threshold and set(d['cases'])=={'common','sparse','full','synthetic'},
          'Wrong port coverage')
    for k,v in d['cases'].items():
        c=v['counts']
        check(c['ticks']==(401 if k=='synthetic' else 56533) and c['enabled']==c['js_enabled']
              and not any(n for key,n in c.items() if key.endswith('_diff'))
              and v['max_abs']['point']<=1.e-6,'Gate implementation differs')


def result(k,locked,threshold,expected):
    name=('locked-' if locked else 'result-')+k
    need='evaluate.py fit.json weights.json model.py inputs-'+('common' if locked else k)+'.json'
    d=report(name,need+(' fixed.json fixed.py' if locked else ''))
    check(d['mode']==k and d['locked']==locked and d['threshold']==threshold and d['primary']=='joint'
          and d['counts']==dict(ticks=56533,walks=63,cuts=63,received=expected),'Replay coverage')
    groups=d['groups']
    ref=groups['all']['scores']['previous']
    if locked and k!='dropout':
        check(ref==read('../moving_grid/schedule-'+k)['values']['support']['scores'],'Fixed baseline')
    if not locked:
        old=(read('../magnetic_path/result-research')['groups']['all']['scores']['previous']
             if k=='research' else read('../reception_path/scores')['scores'][k+'_'+k])
        check(all(old[q]==v for q,v in ref.items()),'Baseline')
    sizes=dict(all=691,multi=475,single=216,changed=98,hand_protocol=260,below_zero=20)
    windows=set(groups)-set(sizes)
    check(set(sizes)<=set(groups) and groups['all']['routes']==25
          and windows and windows<={'fresh','fading','silent'},'Group coverage')
    for tag,g in groups.items():
        b=g['scores']['previous']
        check(set(g['delta'])==ARMS and set(g['scores'])==ARMS|{'previous'}
              and 0<g['routes']<=25,'Comparison arms')
        for arm,s in g['scores'].items():
            score(s,sizes.get(tag,b['references']))
            check(all(s[q]==b[q] for q in ('floor_count','missing','level_changes')),'Floor changed')
            if arm!='previous':
                pair(g['delta'][arm],b,s)
            if tag!='all':
                continue
            check(d['motion'][arm]['ticks']==56533 and d['motion'][arm]['missing']==0,'Trace length')
            for partition in [('single','multi'),windows]:
                for metric in ('references','pass3','pass5','level_changes','floor_count','wrong_xy_only'):
                    check(s[metric]==sum(groups[t]['scores'][arm][metric] for t in partition),'Partition')
            check(groups['changed']['scores'][arm]['pass5']==s['changes_joint'],'Changed floors')


def interruption():
    d=report('interruption','interruption.py fixed.json weights.json locked-full.json locked-dropout.json locked-off.json')
    groups=d['groups']
    keys={'initial','resuming','receiving','gap_first','gap_mid','gap_late'}
    check(set(groups)==keys|{'all','permitted','blocked'} and groups['all']['references']==691,'Phase split')
    for label,parts in [('all',('permitted','blocked')),('permitted',('initial','resuming','receiving')),
                        ('blocked',('gap_first','gap_mid','gap_late'))]:
        check(groups[label]['references']==sum(groups[p]['references'] for p in parts),'Phase size')
        for r in ('3','5'):
            row=groups[label]['metrics'][r]
            pieces=[groups[p]['metrics'][r] for p in parts]
            check(Counter(row['counts'])==sum((Counter(x['counts']) for x in pieces),Counter()),'Phase counts')
            for k,v in row.items():
                if k!='counts':
                    check(v==sum(x[k] for x in pieces),'Phase totals')
    for group in groups.values():
        for r,a in group['metrics'].items():
            totals=a['counts']
            n=group['references']
            check(all(0<=v<=n for v in totals.values()) and
                  totals['full']-totals['previous']==a['missed_after_masking']-a['gained_after_masking'] and
                  totals['joint']-totals['previous']==a['recovered']+a['recovered_other']-a['disrupted'] and
                  0<=a['recovered']<=a['missed_after_masking']<=n-totals['previous'] and
                  0<=a['always_available']<=a['same_floor_misses']<=n-totals['previous'],'Paired attribution')
    for r,a in groups['all']['metrics'].items():
        for k,v in a['counts'].items():
            mode=k if k in ('off','full') else 'dropout'
            arm='previous' if k==mode else k
            ref=read('locked-'+mode)['groups']['all']['scores'][arm]
            check(v==ref['pass'+r],'Interrupted reference')


def verify():
    cut=training()
    for k in ('none','sparse','full','research','common'):
        d=report('inputs-'+k,'prepare.py training.py receiver.py')
        c=d['counts']
        check(k==d['mode'] and c['walks']==c['cuts']==63 and c['ticks']==56533 and
              0<=c['proposed']<=c['available']<=56533,'Lost walks')
        if k!='common':
            result(k,False,cut,c['received'])
    portable(cut)
    fixed=report('fixed','fixed.py ../moving_grid/schedules.py')
    check(fixed['walks']==63 and fixed['prefix_checks']==252 and fixed['ticks']==56533
          and set(fixed['modes'])=={'off','sparse','full','dropout'}
          and max(fixed['prefix_peak_m'].values())<=2.e-4,'Controls')
    for k in fixed['modes']:
        c=fixed['counts'][k]
        check(c['ticks_with_reception']==c['wifi_ticks']+c['ble_ticks']-c['both_ticks'],'Count')
        result(k,True,cut,c['ticks_with_reception'])
    interruption()
    print('Verified gate training, calibration, 8 paired replays and Python/JS decisions.')


if __name__=='__main__':
    verify()
