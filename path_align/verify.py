"""Verify aggregate calibration and replay results without access to the sensor files."""
from collections import Counter
from field16.verify import sources
from future_risk.trees import finite
from segment_motion.verify import pair,score
from . import HERE,MODES,KINDS,SITES,check,read

CUTS=('0.0','0.02','0.05','0.1','0.2','2.0')
ARMS={'fresh','track','center','grid','joint','positive'}


def report(key,deps):
    doc=read(key)
    check(set(deps.split())<=set(doc['source']),'Missing source for '+key)
    sources(doc,HERE)
    return doc


def validate(bank):
    check(set(bank)=={'format','variant','width','bias','trees'} and bank['format']==1
          and bank['variant']=='path_align' and bank['width']==92 and finite(bank['bias'])
          and len(bank['trees'])==90,'Invalid bank')
    for tree in bank['trees']:
        check(1<=len(tree)<=23,'Invalid tree length')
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


def caches(k,train):
    d=report(('train-' if train else 'dev-')+k,'PLAN.md __init__.py aligned.py cache.py')
    c=Counter(d['total'])
    check(d['mode']==k and d['training']==train and set(d['sites'])==set(SITES) and
          c==sum(map(Counter,d['sites'].values()),Counter()),'Split metadata')
    check((c['walks'],c['ticks'],c['cuts'],c['folds'])==
          ((311,139021,20,20) if train else (63,56533,63,5)),'Coverage')
    check(c['long']<=c['advanced']<=c['tracked']<=c['ticks'] and c['fresh']<=c['tracked'],
          'Alignment counts')


def training():
    for k in KINDS:
        caches(k,True)
    req='PLAN.md COMPARISON.md fit.py model.py aligned.py cache.py train-phone.json train-research.json'
    bank=report('weights',req)
    validate(bank['model'])
    f=report('fit',req+' weights.json')
    check(f['max_abs']<=1.e-12 and f['threshold']==bank['threshold'],'Changed weights')
    held=read('../future_risk/held')['total']
    for k in KINDS:
        count=sum(map(Counter,f['sites'][k].values()),Counter())
        check((count['marks'],count['walks'],count['eligible'])==(4032,311,3958)
              and 0<count['samples']<=4*11*count['eligible'],'Bad calibration data')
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


def result(k,threshold):
    caches(k,False)
    d=report('result-'+k,'evaluate.py weights.json fit.json dev-'+k+'.json ../radio_gate/result-'+k+'.json')
    check(d['mode']==k and d['threshold']==threshold and d['primary']=='joint','Method')
    c=d['counts']
    check(c['ticks']==56533 and c['walks']==c['cuts']==63 and
          0<=c['track']+c['center']+c['grid']<=56533,'Trace length')
    groups=d['groups']
    refs=read('../radio_gate/result-'+k)['groups']
    check(set(groups)==set(refs) and all(g['scores']['previous']==refs[tag]['scores']['previous']
          for tag,g in groups.items()),'Different baseline')
    for tag,row in d['diagnosis'].items():
        part=groups[tag]
        a=part['delta']['joint']['5']
        check(row['same_wrong']==part['scores']['previous']['wrong_xy_only']
              and row['available']==row['grid']+row['extra']==row['grid']+row['align']-row['both']
              and 0<=row['above']<=row['picked']<=row['available']<=row['same_wrong']
              and row['shown']==a['gain'] and row['lost']==a['loss'],'Projection diagnosis')
    check(Counter(d['diagnosis']['all'])==Counter(d['diagnosis']['multi'])+
          Counter(d['diagnosis']['single']),'Wrong diagnostic split')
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


def verify():
    cutoff=training()
    for mode in MODES:
        result(mode,cutoff)
    for mode in ('none','research'):
        trace=report('decision-'+mode,'decision.py result-'+mode+'.json')
        result_doc=read('result-'+mode)
        reasons='absent wrong_selection score_rejected not_confirmed limited recovered'.split()
        check(set(trace['groups'])=={'all','multi','single'},'Decision groups')
        for key,c in trace['groups'].items():
            data=result_doc['groups'][key]
            ref=data['scores']['previous']
            check(sum(c[k] for k in reasons)==ref['wrong_xy_only'] and c['same']==ref['floor_count']
                  and c['after']==data['scores']['joint']['pass5'] and c['before']==ref['pass5']
                  and c['lost']==c['lost_on_release']+c['lost_with_wrong_target']+c['lost_with_right_target']
                  and c['recovered']==data['delta']['joint']['5']['gain']
                  and c['lost']==data['delta']['joint']['5']['loss'],'Decision accounting')
    for k in MODES:
        post=report('release-'+k,'release.py RELEASE.md decision.py result-'+k+'.json')
        main=read('result-'+k)
        check(post['exploratory'] and post['cuts']==63 and post['mode']==k,'Exploratory only')
        check(set(post['groups'])=={'all','multi','single','changed'},'Release groups')
        for key,g in post['groups'].items():
            ref=main['groups'][key]
            n=ref['scores']['previous']['references']
            check(all(g['scores'][name]==ref['scores'][name] for name in ('joint','previous'))
                  and set(g['release'])=={'reset','fixed','half'},'Changed controls')
            for name,v in g['release'].items():
                q=g['scores'][name]
                score(q,n)
                pair(v,g['scores']['joint'],q)
                pair(g['delta'][name],g['scores']['previous'],q)
                check(post['motion'][name]['ticks']==56533 and q['floor_count']==g['scores']['joint']['floor_count'],
                      'Release coverage')
    coverage=report('coverage','coverage.py ../tracking/motion.py ../recorder_channels/replay.py')
    tick=Counter(coverage['total'])
    check(tick==sum(map(Counter,coverage['sites'].values()),Counter()) and coverage['minimum']==18
          and not coverage['has_measured_latency'] and tick['walks']==63 and tick['ticks']==56533
          and 0<=tick['rows_pass_only']<=tick['under_rate']<=tick['ticks']
          and 0<=tick['walks']-tick['affected']<=tick['at_least_99pct']<=tick['at_least_95pct']<=63,
          'Sampling metadata')
    for name,key in [('candidate_life','aggregate'),('field_integrity','synthetic')]:
        doc=read('../'+name+'/'+key)
        sources(doc,HERE.parent/name)
        if key=='aggregate':
            a=doc['modes']['research']['multi_joint_5']
            b=a['pools']['grid8']
            check(a['success']==447 and a['horizontal']==22 and
                  sum(b[k] for k in ('now','past_4','past_4_12','past_12_32','past_older','none'))==22
                  and doc['prefix_checks']==252,'Candidate comparison')
        else:
            check(doc['synthetic_only'],'Field diagnostic type')
    print('Verified split, alignment, 4 paired replays, survival and collection safeguards.')


if __name__=='__main__':
    verify()
