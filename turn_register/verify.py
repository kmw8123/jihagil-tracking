"""Offline cross-check of training, controls, snapshots and development scores."""
import math
from collections import Counter
from field16.verify import sources
from corridor_posterior.verify import verify_scores
from . import read,HERE,check

ARMS=('previous','protected','fused','snap','plain','fixed','shape')


def report(key,required):
    d=read(key)
    check(set(required.split())<=set(d['source']),'Incomplete provenance')
    sources(d,HERE)
    return d


def verify():
    i=report('inputs','PLAN.md cache.py ../route_evidence/motion.json')
    d=report('distance','inputs.json GEOMETRY.md estimate.py')
    f=report('views','MODEL.md distance.json model.py replay.py inputs.json')
    m=report('scores','views.json evaluate.py ../route_evidence/motion.json')
    check(i['walks']==f['walks']==f['cuts']==9 and i['ticks']==14739 and
          d['walks']==25 and len(d['beta'])==8 and all(map(math.isfinite,d['beta'])),'Training')
    counts=sum((Counter(v) for v in d['sites'].values()),Counter())
    check(len(d['sites'])==3 and counts['folds']==8 and counts['links']==1428,'Route groups')
    r=m['result']
    verify_scores(r,607,9,14739,ARMS,('other','reversed'))
    base=read('../route_evidence/motion')['result']
    table=r['groups']['all']
    for k,old in [('previous','heading'),('protected','previous'),('fused','fused')]:
        check(all(v==table[k][tag] for tag,v in base['groups']['all'][old].items()
                  if tag not in ('gained','lost')) and
              r['display'][k]['direct']==base['display'][old]['direct'],'Control')
    for part in (('turn','low','unknown'),tuple(d['sites'])):
        for k in ARMS:
            n=sum((Counter(m['detail'][s][k]) for s in part),Counter())
            for tag in ('points','pass3','pass5','gained','lost','change5'):
                check(n[tag]==table[k][tag],'Scoring partition '+tag)
            for s in part:
                a=m['detail'][s][k]
                p=m['detail'][s]['previous']
                check(p['points']==a['points'] and a['pass5']==p['pass5']+a['gained']-a['lost']
                      and 0<=a['pass3']<=a['pass5']<=p['points'],'Incorrect pairing')
    more()
    portability()
    return {key:lag(key) for key in ('delay','pace')}


def more():
    report('transfer','TRANSFER.md transfer.py scores.json')
    report('chain','chain.py SEQUENCE.md compared.json')
    radio=report('radio','receiver.py ../local_likelihood/recovery.json')
    check(radio['signature']==read('../local_likelihood/recovery')['signature'],'Joint trajectory signature')
    report('combined','joint.py chain.json radio.json CROSS.md')
    methods={
      'compared':('previous','shape','consistent','regress','support','hybrid'),
      'chain-scores':('previous','shape','chain','agreed','gate','consensus'),
      'combined-scores':('previous','slow','half','ordered','residual','map')}
    for k,arms in methods.items():
        a=report(k,'compare.py transfer.json' if k=='compared' else 'audit.py '+k.split('-')[0]+'.json')
        r=a['result']
        verify_scores(r,607,9,14739,arms,('other','reversed'))
        table=r['groups']['all']
        if k!='combined-scores':
            for name in ('previous','shape'):
                check(table[name]==read('scores')['result']['groups']['all'][name],'Original baseline')
        else:
            b=table['previous']
            check((b['floor'],b['pass5'],b['pass3'],b['change5'])==(585,492,377,23),'Radio baseline')
        for arm in arms:
            c=table[arm]
            for keys in [('turn','low','unknown'),('CAR','UJITI','UJIUB')]:
                total=sum((Counter(a['detail'][group][arm]) for group in keys),Counter())
                check(all(total[tag]==c[tag] for tag in total),'Group partition')
            if k=='compared':
                continue
            g=a['coverage'][arm]
            check(g['context']['change']['n']==39 and g['adjacent']['over5']['n']==279 and
                  g['origin']['over5']['n']==596 and
                  g['context']['change']['pass5']==c['change5'],'Landmarks')
            for v in g.values():
                total=sum(map(Counter,v.values()),Counter())
                check(total['n']==607 and total['missing']==2 and total['hold5']==6 and
                      total['pass5']==c['pass5'] and total['pass3']==c['pass3'] and
                      total['wrong_floor']+total['horizontal_miss']+total['missing']+total['pass5']==607,
                      'Field counts')


def portability():
    pair=report('review','review.py pace-scores.json inputs.json')
    for arm,previous in [('base',481),('protected',477),('fused',483)]:
        g=pair['groups'][arm]
        a=g['all']
        for keys in (('gyro','no_gyro'),('CAR','UJITI','UJIUB')):
            check(sum((Counter(g[k]) for k in keys),Counter())==Counter(a),'Sensor groups')
        check((a['prior5'],a['after5'],a['after3'],a['before_floor'],a['after_floor'])==
              (previous,501,389,583,585),'Paired baselines')
        ci=pair['paired'][arm]
        check(ci['routes']==5 and ci['recovered']==501-previous and ci['lo']<=ci['hi'],'Paired routes')
        for row in g.values():
            for k in '35':
                check(row['prior'+k]+row['gain'+k]-row['loss'+k]==row['after'+k],'Paired changes')
    seen=report('backtest','CHECK.md backtest.py pace-scores.json')['results']
    check(set(seen)=={'research','none','sparse','full'},'Receiver coverage')
    sites=('2018','2019','2020','2022','2025')
    for mode,r in seen.items():
        verify_scores(r,691,63,56533,('previous','inertial'),sites)
        old=read('../temporal_vote/scores')['scores'][mode]['groups']['all']['cautious']
        check(all(old[t]==r['groups']['all']['previous'][t] for t in ('pass3','pass5','floor','change5')),
              'Five-site screen drift')
    clock=report('clock','CLOCK.md clock.py backtest.json pace-scores.json')
    check(clock['cuts']==72 and set(clock['results'])=={'research','external'},'Clock coverage')
    for k,r in clock['results'].items():
        args=(607,9,14739) if k=='external' else (691,63,56533)
        verify_scores(r,*args,('previous','inertial','vector','speed'),
                      ('other','reversed') if k=='external' else sites)
        ref=read('pace-scores')['result'] if k=='external' else seen['research']
        for arm in ('previous','inertial'):
            check(r['groups']['all'][arm]==ref['groups']['all'][arm],'Prediction consistency')


def lag(key):
    def diagnostic(a):
        check(a['points']==a['missing']+a['wrong_floor']+a['pass5']+a['xy'] and
              0<=a['over10']<=a['xy'] and 0<=a['pass3']<=a['pass5'] and
              a['along_ahead']+a['along_behind']+a['lateral']+a['axis_unclear']==a['xy'] and
              a['visited_before']+a['visited_after']+a['visited_both']+a['outside']==a['xy'],
              'Error budget')
    groups=report('attribution','attribution.py combined-scores.json')['groups']
    for a in groups.values():
        diagnostic(a)
    for part in [('CAR','UJITI','UJIUB'),('gyro','no_gyro'),('transition','same'),
                 ('over5','near'),('prior_xy','rest')]:
        check(sum((Counter(groups[k]) for k in part),Counter())==Counter(groups['all']),'Diagnostic subgroups')
    d=report(key,'delay.py DELAY.md attribution.json' if key=='delay' else 'pace.py PACE.md delay-scores.json')
    check(d['walks']==d['cuts']==9,'Prefix checks')
    m=report(key+'-scores','delay_score.py delay.json attribution.py' if key=='delay'
             else 'pace_score.py pace.json attribution.py')
    arms=(('previous','screen','imu','short','blend','long') if key=='delay'
          else ('previous','inertial','paired','paced','mild'))
    r=m['result']
    verify_scores(r,607,9,14739,arms,('other','reversed'))
    table=r['groups']['all']
    check(m['direction']['previous']==groups['all'],'Changed starting display')
    for k in arms:
        a=m['direction'][k]
        diagnostic(a)
        check(all(a[tag]==table[k][tag] for tag in ('points','pass5','pass3','missing'))
              and a['xy']==table[k]['wrong_xy'] and a['points']-a['wrong_floor']-a['missing']==585,
              'Unpaired diagnostic')
        g=m['coverage'][k]
        check(g['context']['change']['pass5']==table[k]['change5']
              and g['adjacent']['over5']['n']==279 and g['origin']['over5']['n']==596,
              'Altered mark windows')
        for v in g.values():
            total=sum(map(Counter,v.values()),Counter())
            check(total['n']==607 and total['pass5']==a['pass5'] and total['pass3']==a['pass3'],
                  'Field and trajectory disagreement')
    return {k:(v['pass3'],v['pass5']) for k,v in table.items()}


if __name__=='__main__':
    print(verify())
