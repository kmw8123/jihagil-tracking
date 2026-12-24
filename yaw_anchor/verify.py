from collections import Counter
from field16.verify import sources
from magnetic_fix.verify import validate
from . import check,read,HERE,SITES,MODES

CONTROLS=('map','gps','sparse','radio','combined')
TRACKS=('turn','rebase','joint','capped')
ARMS=('previous','rotation_only','replace','blend')


def checked(key,required):
    d=read(key)
    check(set(required.split())<=set(d['source']),'Missing dependency '+key)
    sources(d,HERE)
    return d


def inputs():
    d=checked('inputs','PLAN.md __init__.py sensors.py ../tracking/attitude.py ../recovery/refresh.py')
    packet=checked('packets','PLAN.md packets.py ../slot_signal/extract.py')
    for part,total in [('train',(311,139021,4,9)),('validation',(63,56533,1,6))]:
        s=d['counts'][part]
        check((s['walks'],s['ticks'],s['missing'],s['cuts'])==total and
              0<s['gps']<=s['ticks'],'Input counts')
        a=packet['counts'][part]
        check(a['walks']==total[0] and a['repeats']>=0 and a['events']>0,'Raw events')
    net=checked('weights','fit.py radio.py inputs.json packets.json')
    check(0<=net['max_diff']<=1.e-11 and set(net['sites'])==set(SITES),'Likelihood fit')
    validate(net['model'],'risk',24,76)
    check(net['total']['walks']==311 and net['total']['scans']==5502
          and Counter(net['total'])==sum(map(Counter,net['sites'].values()),Counter()),'Fit records')
    for row in net['sites'].values():
        check(0<=row['first']<=row['best']<=row['scans'] and 0<=row['learned']<=row['best']
              and row['best']<=row['positive']<=row['candidates'] and row['candidates']==16*row['scans']
              and row['folds']==4,'Training comparison')
    stream=checked('fixes','weights.json fixes.py')
    a,b=stream['counts']['full'],stream['counts']['sparse']
    check(a['walks']==b['walks']==63 and a['cuts']==b['cuts']==6 and a['ticks']==b['ticks']==56533
          and 0==b['ble']<a['ble'] and 0<b['wifi']<a['wifi'],'Radio schedules')
    fr=checked('freeze','fixes.json freeze.py pose.py FILTER.md')
    check(Counter(fr['total'])==sum(map(Counter,fr['sites'].values()),Counter())
         and fr['total']==dict(walks=63,ticks=56533,cuts=63,natural=1,views=315),'Frozen output')


def score(x,ref,n):
    check(x['points']==n and 0<=x['pass3']<=x['pass5']<=x['horizontal5']<=n
          and x['pass5']<=x['floor']<=n and x['pass5']+x['wrong_xy']==x['floor']
          and x['pass5']+x['wrong_floor']==x['horizontal5']
          and x['floor']+x['wrong_floor']+x['both']==n
          and 0<=x['change5']<=x['change']<=n and not x['missing']
          and x['pass5']==ref['pass5']+x['gained']-x['lost']
          and 0<=x['lost']<=ref['pass5'] and 0<=x['gained']<=n-ref['pass5']
          and 0<=x['median']<=x['p90'] and 0<=x['mean']<=x['rmse']+.0001,'Paired scores')


def combined(t,k,parts):
    for label in ('walks','points','pass3','pass5','horizontal5','floor','change','change5',
                  'gained','lost','wrong_xy','wrong_floor','both'):
        check(t['all'][k][label]==sum(t[p][k][label] for p in parts),'Strata mismatch')


def verify():
    inputs()
    scores=checked('scores','freeze.json evaluate.py ../route_transfer/evaluate.py')
    t=scores['groups']
    sizes={'all':691,'absent':9,'masked':682,'multi':475,'single':216}
    sizes.update(dict(zip(SITES,(177,83,99,288,44))))
    check(set(t)==set(sizes),'Missing evaluation groups')
    for key,n in sizes.items():
        d=t[key]
        check(set(d)=={'relative'}|{a+'_'+b for a in CONTROLS for b in TRACKS},'Incomplete methods')
        for k,v in d.items():
            score(v,d['relative'],n)
            check(v['floor']==d['relative']['floor'],'Different floor prior')
            if k.endswith('_capped'):
                check(v['max_step']<=1.5 and v['over3mps']==0,'Velocity')
        for mode in CONTROLS:
            for name,c in scores['pairs'][key][mode].items():
                check(d[mode+'_capped']['pass5']==d[name]['pass5']+c['gained']-c['lost'],'Pair')
    for k,v in t['all'].items():
        check((v['ticks'],v['walks'],v['change'])==(56533,63,98),'Display coverage')
        for parts in [('absent','masked'),('multi','single'),SITES]:
            combined(t,k,parts)
    switched=checked('switch','switch.py scores.json SWITCH.md ../floor_atlas/conditional.json')
    check(switched['controls']==dict(walks=63,ticks=56533,active=875,affected=1,cuts=63),'Detector')
    check(set(switched['scores'])==set(MODES),'Legacy schedules')
    for mode,result in switched['scores'].items():
        g=result['groups']
        check(g['all']['previous']['pass5']=={'research':659,'full':656,'sparse':601,'none':585}[mode],
             'Different incumbent')
        for k in ARMS:
            v=result['displays'][k]
            check(v['ticks']==56533 and v['over3mps']==0,'Speed limit')
            for key,n in [('all',691),('multi',475),('single',216),('absent',9),('observed',682)]:
                score(g[key][k],g[key]['previous'],n)
                check(g[key][k]['floor']==g[key]['previous']['floor'],'Changed incumbent level')
            check(g['observed'][k]==g['observed']['previous'],'Interference')
            for parts in [('multi','single'),('observed','absent')]:
                combined(g,k,parts)
            r=result['paired'][k]
            check(r['routes']==25 and r['better']+r['worse']<=1 and r['lo']<=r['hi'] and
                  r['recovered']==g['all'][k]['pass5']-g['all']['previous']['pass5'],'Resampling')
    motion=checked('motion','switch.json MOTION.md motion.py')['groups']
    check(set(motion)=={'missing','stress'},'Wrong display controls')
    for part,rows in motion.items():
        natural=part=='missing'
        check(set(rows)==(set(MODES) if natural else {'gps','sparse','radio','combined'}),'Replay mode')
        for mode,arms in rows.items():
            check(set(arms)=={'replace','lowpass','brake'},'Motion controls')
            if natural:
                incumbent=switched['scores'][mode]
                reference=incumbent['groups']['all']['replace']
                check(arms['replace']['direct']==incumbent['displays']['replace']['reversals'],'Turns')
            else:
                reference=t['all'][mode+'_capped']
            for k in ('points','floor','pass3','pass5','wrong_xy','wrong_floor','both','change5'):
                check(arms['replace'][k]==reference[k],'Comparison changed')
            for k,v in arms.items():
                score(v,arms['replace'],691)
                check(v['ticks']==56533 and v['walks']==63 and v['floor']==reference['floor']
                      and v['changes']==(875 if natural else 56533)
                      and 0<=v['direct']<=v['within_two']<v['ticks']
                      and 0<=v['brakes']<v['changes'] and (k=='brake' or v['brakes']==0)
                      and 0<=v['lag'] and 0<v['length']<v['ticks']*1.5,'Motion bounds')
    m=motion['missing']['research']['brake']
    check([m[k] for k in ('pass5','pass3','floor','wrong_xy','wrong_floor','both','brakes',
                            'direct','within_two')]==[661,598,686,25,1,4,65,1120,1647],'Research summary')
    return True


if __name__=='__main__':
    verify()
    print('Verified RF training, inertial masks, trajectory replays and paired comparisons')
