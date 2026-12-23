"""Check shipped summaries and comparisons without raw sensors or model packages."""
from collections import Counter
from field16.verify import sources
from . import HERE,SITES,check,read

NAMES=('all','removed','absent',*SITES)
TOTALS={'all':(63,691,98),'removed':(51,547,66),'absent':(12,144,32),
        '2018':(15,177,8),'2019':(9,83,8),'2020':(13,99,12),'2022':(12,144,32),'2025':(2,44,6)}


def doc(name,keys):
    d=read(name)
    check(set(keys.split())<=set(d['source']),'Missing inputs '+name)
    sources(d,HERE)
    return d


def score(x,group):
    _,n,s=TOTALS[group]
    f=x['floor_count']
    xy=x['xy_count']
    hit=x['pass5']
    cf=x['change_floor']
    check(x['references']==n and x['level_changes']==s and x['no_fix']==x['missing']==0
          and 0<=x['pass3']<=hit==x['joint']<=min(xy,f)<=max(xy,f)<=n
          and 0<=x['change_pass3']<=x['changes_joint']<=cf<=min(f,s)
          and x['changes_joint']<=hit and f-cf<=n-s
          and x['pass3']-x['change_pass3']<=hit-x['changes_joint']<=f-cf
          and x['wrong_xy_only']==f-hit and x['wrong_floor_only']==xy-hit
          and x['wrong_both']==n+hit-f-xy and x['wrong_both']>=0
          and x['median_m']<=x['p90_m'],'Inconsistent markers '+group)
    for key,num in [('joint_pct',hit),('joint_3m_pct',x['pass3']),('horizontal_5m_pct',xy),('floor_pct',f)]:
        check(x[key]==round(100.*num/n,2),'Wrong percentage')


def pair(q,base,other):
    for label,name in [('floor','floor_count'),('switch','change_floor'),('3','pass3'),('5','pass5')]:
        n=base['level_changes' if label=='switch' else 'references']
        x=q[label]
        check(0<=x['loss']<=base[name]<=n-x['gain']<=n and
              other[name]-base[name]==x['gain']-x['loss'],'Invalid pair')
        if label in ('3','5'):
            check(abs(100.*(other[name]-base[name])/n-x['delta_pp'])<=.000051 and
                  -100<=x['resample_pp'][0]<=x['resample_pp'][1]<=100,'Bad effect')


def groups(data,names):
    check(set(data)==set(NAMES),'Coverage')
    for key,d in data.items():
        check(0<d['routes']<=d['walks']==TOTALS[key][0] and
              set(d['scores'])==set(names) and set(d['paired'])==set(names)-{'masked'},'Cohort')
        for k,x in d['scores'].items():
            score(x,key)
            if k!='masked':
                pair(d['paired'][k],d['scores']['masked'],x)
    for main,parts in [('all',('removed','absent')),('removed',SITES)]:
        for k in names:
            for metric in ('pass3','pass5','floor_count','xy_count','change_floor','changes_joint'):
                check(data[main]['scores'][k][metric]==sum(data[g]['scores'][k][metric] for g in parts),
                      'Subgroup total')


def inputs():
    mask=doc('masked','replay.py PLAN.md ../recorder_channels/replay.py')
    totals=sum([Counter(x) for x in mask['sites'].values()],Counter())
    check(totals==mask['total'] and totals['ticks']==56533 and totals['walks']==63 and
          totals['pressure']==51 and totals['checked']==5 and len(mask['index'])==64,'Input counts')
    d=doc('display','display.py masked.json ../walk_graph/stream-phone.json')['counts']
    check(d['ticks']==totals['ticks'] and d['untouched']==12 and d['walks']==63 and
          0<d['changed_step']<=d['ticks'] and 0<d['changed_xy']<=d['ticks'],'Position inputs')
    models=doc('trained','signals.py LEVEL_PLAN.md')['sites']
    check(set(models)==set(SITES) and sum(x['walks'] for x in models.values())==311 and
          sum(x['marks'] for x in models.values())==4032,'Training counts')
    for m in models.values():
        check(len(m['sha'])==64 and m['mag']['features']==36,'Model')
        for kind in ('mag','radio'):
            q=m[kind]
            check(q['trees']==96 and 0<q['labeled']<=min(q['rows'],m['marks']) and q['classes']>1,
                  'Training rows')
    a=doc('storeys','trained.json predict.py controller.py ../walk_graph/live-timed.json')
    check(a['clock']==read('../walk_graph/live-timed')['clock'] and
          sum([Counter(x) for x in a['sites'].values()],Counter())==a['total'] and
          a['total']['walks']==63 and a['total']['ticks']==56533 and
          0<a['total']['timed']<=a['total']['full']<=56533,'Receiver count')
    for k in ('mag','timed','full','restored'):
        m=doc(k,'propagate.py display.json'+(' storeys.json' if k!='restored' else ''))['counts']
        check(m['walks']==63 and m['ticks']==56533 and m['control']==5 and 5<=m['replayed']<=63,
              'Recomputed tracks')
        if k=='restored':
            check(m['changed_level']==totals['changed_floor'],'Floor ablation')


def comparisons():
    base=doc('results','evaluate.py display.json ../walk_graph/pressure.json')['groups']
    groups(base,('original','masked','floor_only','masked_original_level'))
    ref=read('../walk_graph/pressure')['results']['phone']
    for k,tag in (('removed','with'),('absent','none')):
        check(base[k]['scores']['original']['pass5']==ref[tag]['joint'],'Original comparison')
    a=doc('comparison','score.py JOINT.md results.json full.json timed.json mag.json restored.json')
    arms=('mag','timed','full','restored')
    groups(a['groups'],('original','masked',*arms,*(k+'_floor_only' for k in arms)))
    for key,x in a['groups'].items():
        z=x['scores']
        check(z['original']==base[key]['scores']['original'] and z['masked']==base[key]['scores']['masked']
              and z['restored_floor_only']==base[key]['scores']['masked_original_level'],'Changed replay')
        for k in arms:
            check(z[k+'_floor_only']['xy_count']==z['masked']['xy_count'] and
                  z[k+'_floor_only']['floor_count']==z[k]['floor_count'],'Storey swap')
    for kind in ('original','masked','full'):
        x=doc('joint-'+kind,'joint.py JOINT.md ../walk_graph/live-full.json')
        check(x['samples']==read('../walk_graph/live-full')['samples'],'Changed signal availability')
    b=doc('joint','joint_score.py comparison.json joint-masked.json joint-full.json joint-original.json')
    for method,rows in b['results'].items():
        groups(rows,('original','masked','full'))
        for k,x in rows.items():
            for name,z in x['scores'].items():
                src=a['groups'][k]['scores'][name]
                check((z['floor_count'],z['change_floor'])==(src['floor_count'],src['change_floor']),
                      'Unexpected level change')
        expected=read('../walk_graph/live-full')['values'][method]['scores']
        check(all(rows['all']['scores']['original'][key]==v for key,v in expected.items()),
              'Different radio reference')
    return a,b


def stability(a,b):
    posterior=doc('posterior','filter.py FILTER.md posterior.py comparison.json')
    c=doc('stability','post_score.py joint.json posterior.json')
    check(c['total']['walks']==63 and posterior['total']['radio']==read('storeys')['total']['full']
          and c['motion']['filtered']['switches']==posterior['total']['switches'],'HMM')
    for method,rows in c['results'].items():
        ref=a['groups'] if method=='prior' else b['results'][method]
        check(set(rows)==set(NAMES),'Filter groups')
        for k,x in rows.items():
            check(x['first']==ref[k]['scores']['full'] and
                  x['filtered']['floor_count']==c['results']['prior'][k]['filtered']['floor_count'],
                  'Filter control')
            score(x['filtered'],k)
            pair(x['paired'],x['first'],x['filtered'])
    report=doc('policy','policy.py POLICY.md posterior.json stability.json')
    groups(report['groups'],('masked','policy'))
    for k,x in report['groups'].items():
        baseline=b['results']['fusion'][k]['scores']['original']
        selected=c['results']['fusion'][k]['filtered'] if k=='absent' else baseline
        check(x['scores']['masked']==baseline and (k=='all' or x['scores']['policy']==selected),
              'Wrong launch branch')
    check(report['counts']['barometer']==51 and report['counts']['walks']==63,'Pressure split')


def changes(data=None):
    if data is None:
        data=doc('change','policy.json change.py CHANGE.md ../tracking/train.py')['groups']
    expected=read('policy')['groups']
    check(set(data)=={'all','removed','absent'},'Subsets')
    for k,v in data.items():
        target=expected[k]['scores']['policy']
        total=Counter(v['all'])
        check(all(total[name]==target[key] for name,key in zip(
            ('marks','pass3','pass5','xy','level','both'),
            ('references','pass3','pass5','wrong_xy_only','wrong_floor_only','wrong_both'),strict=True))
            and total==Counter(v['same'])+Counter(v['new'])
            and v['new']['marks']==target['level_changes']
            and v['new']['pass5']==target['changes_joint'],'Consecutive marks')
        keys={'all','new','same'}
        for name in ('new','same'):
            for suffix in (('known','hit','miss'),('age_none','age_2','age_5','age_10','age_later')):
                group=[name+'_'+s for s in suffix]
                keys.update(group)
                check(Counter(v[name])==sum((Counter(v.get(g,{})) for g in group),Counter()),
                      'Change group')
        check(set(v)<=keys,'Unplanned category')
        for group,row in v.items():
            c=Counter(row)
            check(all(type(z) is int and z>=0 for z in c.values())
                  and c['marks']==c['xy']+c['level']+c['both']+c['pass5']
                  and c['level']+c['both']==c['unchanged_wrong']+c['changed_wrong']
                  and c['xy_angle']+c['xy_length']+c['xy_short']==c['xy']
                  and c['pass3']<=c['pass5'] and c['xy_vector5']<=min(c['xy'],c['vector5'])
                  and max(c['vector5'],c['multiple']+c['no_switch'])<=c['marks']
                  and max(c['xy_prior'],c['xy_recovery'],c['xy_adaptive'])<=c['xy_any']
                  <=min(c['xy'],c['xy_prior']+c['xy_recovery']+c['xy_adaptive']),'Bad count')
            if k=='all':
                check(c==sum((Counter(data[h].get(group,{})) for h in ('removed','absent')),Counter()),
                      'Barometer subsets')


def verify():
    inputs()
    a,b=comparisons()
    stability(a,b)
    changes()
    print('Checked 311 training walks, 51 masked and 12 unmodified replays, storeys, XY and paired outcomes.')


if __name__=='__main__':
    verify()
