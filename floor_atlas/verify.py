"""Check committed source lineage and aggregate arithmetic without local measurements."""
from collections import Counter
from field16.verify import sources
from magnetic_fix.verify import validate
from . import check,read,HERE,SITES

ARMS=('prior','map','learned','guarded')
SPLITS={'train':(311,139021,42,20,20),'validation':(63,56533,12,63,5)}
OPTIONS=(.55,.7,.8,.9,.95,1.01)


def checked(key,need):
    d=read(key)
    check(set(need.split())<=set(d['source']),'Missing source file')
    sources(d,HERE)
    return d


def inputs():
    tab=checked('inputs','PLAN.md sensors.py __init__.py')
    for k,(n,ticks,missing,cuts,folds) in SPLITS.items():
        check(tab['counts'][k]==dict(walks=n,ticks=ticks,absent=missing,cuts=5),'Signal totals')
        replay=checked(k,'graph.py inputs.json replay.py')
        total=replay['total']
        check(replay['source'].items()>=tab['source'].items() and set(replay['sites'])==set(SITES)
              and Counter(total)==sum(map(Counter,replay['sites'].values()),Counter())
              and (total['ticks'],total['walks'],total['cuts'],total['folds'])==(ticks,n,cuts,folds)
              and ticks<=2*total['steps']<=ticks+n,'Replay totals')


def fitted():
    d=checked('fit','weights.json train.json fit.py gate.py')
    a=checked('weights','train.json fit.py gate.py')
    check(a['source'].items()<d['source'].items() and a['cut']==d['cut'] and
          0<=d['max_error']<1.e-11,'Serialized fit')
    validate(a['model'],'risk',56,80)
    n=d['total']['points']
    check(d['total']['walks']==311 and n==4032 and d['floor_checks']==20 and d['total']['used']<=n and
          d['total']['rows']>=2*d['total']['used'] and set(d['sites'])==set(d['folds'])==set(SITES)
          and Counter(d['total'])==sum(map(Counter,d['sites'].values()),Counter()),'Training sample')
    for c in OPTIONS:
        total=d['pooled'][str(c)]
        check(total['points']==n and total['floor']<=n and
              total.get('back10',0)<=total['switches'] and
              Counter(total)==sum([Counter(x[str(c)]) for x in d['folds'].values()],Counter()),'Validation folds')
    def key(c):
        t=d['pooled'][str(c)]
        return (t['floor']-t.get('back10',0),t['floor'],-t['switches'],c)
    check(max(OPTIONS,key=key)==a['cut'],'Policy selection')
    return a['cut']


def check_scores(d):
    table=d['groups']
    for key,row in table.items():
        check(set(row)==set(ARMS),'Arms changed')
        ref=row['prior']
        for a,x in row.items():
            n=x['points']
            check(all(type(v)==int and v>=0 for v in x.values()),'Counts')
            check(n==ref['points'] and x['walks']==ref['walks'] and
                  x['pass3']<=x['pass5']<=x['floor']<=n and x['floor']==x['pass5']+x['xy_only']
                  and x['floor']+x['both']+x['floor_only']==n and
                  x['floor']==ref['floor']+x['fixed']-x['broken'] and
                  x['pass5']==ref['pass5']+x['gained']-x['lost'] and
                  x['gained']<=x['fixed'] and x['lost']<=x['broken'] and
                  x['pass5']+x['floor_only']==ref['pass5']+ref['floor_only'],'Paired events')
    for arm in ARMS:
        for whole,parts in [('all',SITES),('all',('change','stable')),('all',('single','multi')),
            ('all',('absent','present' if 'present' in table else 'suppressed')),
            ('absent',('absent_change','absent_stable'))]:
            partsum=sum([Counter(table[k][arm]) for k in parts],Counter())
            expected=Counter(table[whole][arm])
            if parts[0].endswith('change'):
                del expected['walks'],partsum['walks']
            check(partsum==expected,'Broken partition')
        st=d['displays'][arm]
        check(st['walks']==63 and st['ticks']==56533 and st['back10']<=st['switches'] and
              st['other']<=st['ticks'] and (arm!='prior' or not st['other']),'Display totals')


def calibrated():
    strict=checked('confidence','confidence.py joint.py train.json FIX.md')
    second=checked('repeat','repeat.py joint.py train.json AGAIN.md')
    for net in (strict,second):
        validate(net['model'],'risk',67,75)
        check(0<=net['difference']<1.e-11,'Probability conversion')
    check(strict['marks']==4032 and sum(v['hits'] for v in strict['folds'].values())==strict['pass5']
          and strict['pass5']==second['pooled']['route']['pass5'],'Inconsistent route coverage')
    t=second['total']
    check(sum(map(Counter,second['sites'].values()),Counter())==Counter(t) and
          (t['total'],t['ticks'],t['walks'],t['cuts'])==(4032,139021,311,20)
          and 0<=t['same_hit']<=t['same']<=t['total'] and t['same_hit']<=t['hits']
          and t['hits']==second['pooled']['repeat']['pass5'],'Duplicate records')
    tab=checked('combined','confidence.json repeat.json results.json combine.py')
    check(tab['controls']==dict(walks=126,ticks=113066,cuts=126),'Paired replays')
    candidates=(.5,.6,.7,.8,.85,.9,.925,.95,.975,.99,1.01)
    curves=[strict['pooled'],second['pooled']['repeat']['curve'],second['pooled']['route']['curve']]
    for cut in candidates:
        key=str(cut)
        check(Counter(curves[0][key])==sum([Counter(v['curve'][key])
            for v in strict['folds'].values()],Counter()),'Calibration counts')
    for bound,rows in [(4032,curves),(691,list(tab['accepted'].values()))]:
        for curve in rows:
            prev=bound
            for c in candidates:
                d=curve[str(c)]
                check(0<=d['pass5']<=d['used']<=prev,'Non-monotone curve')
                prev=d['used']
            check(prev==0,'Skip threshold')
    for net,cur in [(strict,curves[:1]),(second,curves[1:])]:
        valid=[c for c in candidates if all(r[str(c)]['used']>=50 and
            r[str(c)]['pass5']>=.95*r[str(c)]['used'] for r in cur)]
        check(net['cut']==(valid+[1.01])[0],'Changed cutoff')
    for mode,baseline in [('none',584),('research',658)]:
        doc=tab['conditions'][mode]
        s=doc['groups']
        motion=doc['displays']
        check(s['all']['prior']['pass5']==baseline and len(motion)==7,'Wrong control')
        for name,d in motion.items():
            check(d['ticks']==56533 and d['walks']==63 and d['switches']>=d['back10'],'Motion totals')
            if not name.endswith('_direct'):
                check(d['over3mps']<=motion['prior']['over3mps'],'New speed violation')
            for subset,n in [('all',691),('single',216),('multi',475),('absent',144),('change',98),
                             ('present',547),('absent_change',32)]:
                a=s[subset][name]
                b=s[subset]['prior']
                check(a['points']==n and 0<=a['pass3']<=a['pass5']<=a['floor']<=n
                     and a['pass5']==b['pass5']+a['gained']-a['lost']
                     and a['floor']==b['floor']+a['fixed']-a['broken'],'Joint paired result')
            for left,right in [('present','absent'),('multi','single')]:
                check(Counter(s[left][name])+Counter(s[right][name])==Counter(s['all'][name]),'Subset fit')
            check(not s['present'][name]['fixed'] and not s['present'][name]['broken'],'Pressure overlay')
        for name,net in [('confidence',strict),('repeat',second)]:
            if net['cut']==1.01:
                check(s['all'][name+'_primary']==s['all']['prior'] and
                    motion[name+'_primary']==motion['prior'],'Abstention failed')


def conditions():
    d=checked('conditional','conditional.py AFTER.md combined.json support.json')
    check(d['cut']==.8 and d['samples']==10000 and set(d['scores'])=={'none','sparse','full','research'},
          'Sensor schedules')
    for mode,group in d['scores'].items():
        check(d['totals'][mode]==dict(walks=63,ticks=56533,cuts=63,active=12),'Coverage')
        t=group['groups']
        check(t['all']['previous']['pass5']=={'none':584,'sparse':600,'full':655,'research':658}[mode],
              'Changed schedule')
        for k in ('previous','location','height'):
            display=group['displays'][k]
            check(display['ticks']==56533 and display['over3mps']<=group['displays']['previous']['over3mps']
                 and display['back10']<=display['switches'],'Speed limit')
            check(t['present'][k]==t['present']['previous'],'Changed pressure input')
            for key,n in [('all',691),('change',98),('stable',593),('multi',475),('single',216),
                          ('present',547),('absent',144),('absent_change',32),('absent_stable',112)]:
                v=t[key][k]
                ref=t[key]['previous']
                check(v['points']==n and 0<=v['pass3']<=v['pass5']<=v['floor']<=n and
                    v['pass5']==ref['pass5']+v['gained']-v['lost'] and
                    v['floor']==ref['floor']+v['fixed']-v['broken'],'Paired totals')
            for a,b,c in [('all','change','stable'),('all','multi','single'),('all','present','absent'),
                          ('absent','absent_change','absent_stable')]:
                check(Counter(t[a][k])==Counter(t[b][k])+Counter(t[c][k]),'Subgroup')
            u=group['paired'][k]
            check(u['routes']==25 and u['better']+u['worse']<=25 and u['lo']<=u['hi'] and
                u['recovered']==t['all'][k]['pass5']-t['all']['previous']['pass5'],'Route uncertainty')
        if mode in ('research','none'):
            a=read('combined')['conditions'][mode]['groups']['absent']
            check(a['repeat_limited']==t['absent']['location'],'Existing absence control')


def verify():
    inputs()
    conditions()
    scope=checked('support','support.py train.json validation.json results.json')
    for key,n in [('train',4032),('validation',691)]:
        row=scope['parts'][key]
        check(set(row['coverage'])<={'point','edge','unseen'} and row['total']['points']==n and
            sum(map(Counter,row['coverage'].values()),Counter())==Counter(row['total']),'Graph support')
        for c in row['coverage'].values():
            check(0<=c['pass5']<=c['floor']<=c['points'],'Coverage counts')
    check(scope['parts']['validation']['total']['pass5']==
          read('results')['conditions']['masked_all']['groups']['all']['map']['pass5'],'Graph mode')
    cut=fitted()
    calibrated()
    doc=checked('results','weights.json evaluate.py validation.json fit.json ../magnetic_fix/availability.json')
    check(doc['cut']==cut and doc['velocity']==dict(walks=12,ticks=15101),'Absent arm')
    groups=doc['conditions']
    check(set(groups)=={'masked_all','none','research'},'Required arms')
    for mode,d in groups.items():
        check_scores(d)
        a=d['groups']
        for key,n in [('all',691),('change',98),('absent',144),('absent_change',32),
                      ('multi',475),('single',216)]:
            check(a[key]['prior']['points']==n,'Wrong subset')
        if mode=='masked_all':
            check(a['all']['prior']['floor']==513 and a['absent']['prior']['floor']==125,'V3 comparison')
        else:
            check(a['all']['prior']['pass5']==(584 if mode=='none' else 658) and
                  a['absent']['prior']['floor']==(127 if mode=='none' else 139) and
                  all(m==a['present']['prior'] for m in a['present'].values()),'Changed baseline')
    return True


if __name__=='__main__':
    verify()
    print('Verified masked replay, training splits and paired marker counts')
