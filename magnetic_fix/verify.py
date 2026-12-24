"""Verify aggregate calibration and replay results without access to the sensor files."""
from collections import Counter
from field16.verify import sources
from future_risk.trees import finite
from segment_motion.verify import pair,score
from . import HERE,CUTS,MODES,SITES,check,read

THRESHOLDS=(.0,.1,.2,.35,.5,2.)


def report(key,deps):
    doc=read(key)
    check(set(deps.split())<=set(doc['source']),'Missing source for '+key)
    sources(doc,HERE)
    return doc


def validate(bank,variant,width,count):
    check(set(bank)=={'format','variant','width','bias','trees'} and bank['format']==1
          and bank['variant']==variant and bank['width']==width and finite(bank['bias'])
          and len(bank['trees'])==count,'Invalid bank')
    for tree in bank['trees']:
        check(1<=len(tree)<=23,'Invalid tree length')
        used={0}
        for j,node in enumerate(tree):
            check(j in used,'Unreachable node')
            if finite(node):
                continue
            check(type(node) is list and len(node)==4,'Invalid branch')
            col,cut,left,right=node
            check(type(col) is int and 0<=col<width and finite(cut),'Invalid feature')
            for child in (left,right):
                check(type(child) is int and j<child<len(tree) and child not in used,'Invalid child')
                used.add(child)


def inputs():
    streams=report('stream','fit.json stream.py dev.json weights.json')
    for key,walks,ticks,cuts in [('dev',63,56533,5),('train',311,139021,20)]:
        d=report(key,'PLAN.md grids.py __init__.py ../matched_prior/session.py')
        c=d['total']
        check(set(d['sites'])==set(SITES) and Counter(c)==sum(map(Counter,d['sites'].values()),Counter())
              and (c['walks'],c['ticks'],c['cuts'])==(walks,ticks,cuts),'Grid totals')
        a=streams['totals'][key]
        check(a['walks']==walks and a['ticks']==ticks and a['cuts']==5
              and 0<a['strong']<=ticks,'Matching conditions')


def totals(f):
    check(set(f['sites'])==set(f['folds'])==set(SITES) and f['max_abs']<=1.e-12,'Calibration sites')
    d=f['total']
    check(Counter(d)==sum(map(Counter,f['sites'].values()),Counter())
          and (d['walks'],d['ticks'],d['marks'])==(311,139021,4032),'Sample count')
    for c,t in f['summary'].items():
        check(Counter(t)==sum((Counter(a[c]) for a in f['folds'].values()),Counter()),'Pooled counts')


def training():
    deps='PLAN.md train.json model.py fit.py ../future_risk/trees.py'
    f=report('fit',deps+' weights.json')
    a=report('weights',deps)
    totals(f)
    validate(a['model'],'risk',65,85)
    d=f['total']
    check(0<=d['available']<=d['covered']<=d['eligible']==3958 and
          d['covered']<=d['samples']<=16*d['eligible'],'Training coverage')
    selection=[]
    for s,cells in list(f['folds'].items())+[('pooled',f['summary'])]:
        prev=(f['sites'][s] if s!='pooled' else d)['covered']
        for c in CUTS:
            r=Counter(cells[str(c)])
            check(0<=r['pass3']<=r['pass5']<=r['accepted']<=prev
                  and 0<=r['over15']<=r['accepted']-r['pass5'],'Precision curve')
            prev=r['accepted']
            if s=='pooled' and prev>=150 and 20*r['pass5']>=19*prev:
                selection.append(c)
        check(prev==0,'Disabled operating point')
    check(a['threshold']==f['threshold']==(selection or [1.01])[0],'Chosen confidence')
    return f['threshold']


def calibration(k,reference):
    deps='stream.json CALIBRATION.md gate.py train_gate.py'
    w=report('gate-'+k,deps)
    f=report('calibration-'+k,deps+' gate-'+k+'.json')
    totals(f)
    validate(w['model'],'gate',49,65)
    check(f['total']['positive']+f['total']['negative']<=f['total']['samples']<=4032
          and f['summary']['2.0']['pass5']==reference,'Training baseline')
    for s,cells in f['folds'].items():
        for cut in THRESHOLDS:
            r=Counter(cells[str(cut)])
            check(r['marks']==f['sites'][s]['marks'] and 0<=r['pass3']<=r['pass5']<=r['marks']
                  and r['pass5']==cells['2.0']['pass5']+r['gain']-r['loss'],'Gate controls')
    def key(c):
        r=[Counter(a[str(c)]) for a in f['folds'].values()]
        return tuple(sum(sign*s[m]/s['marks'] for s in r) for m,sign in
                     (('pass5',1),('loss',-1),('pass3',1)))+(c,)
    check(f['kind']==w['kind']==k and f['threshold']==w['threshold']==max(THRESHOLDS,key=key),
          'Gate selection')
    return f['threshold']


def cross(doc):
    table=doc['switches']
    check(table['labels']==['within3','to5','to8','to15','over15','floor']
          and set(table['counts'])=={'all','single','multi','changed'},'Switch groups')
    for tag,a in table['counts'].items():
        g=doc['groups'][tag]
        check(len(a)==6 and all(len(r)==6 and all(type(x) is int and x>=0 for x in r) for r in a),
              'Invalid table')
        for grid,arm in [(a,'previous'),(list(zip(*a)),'primary')]:
            b=list(map(sum,grid))
            s=g['scores'][arm]
            check(sum(b)==s['references'] and b[0]==s['pass3'] and sum(b[:2])==s['pass5']
                  and b[5]==a[5][5]==s['references']-s['floor_count'],'Score bins')
        for size in (1,2):
            delta=g['delta']['primary'][str(2*size+1)]
            check(sum(sum(r[:size]) for r in a[size:])==delta['gain']
                  and sum(sum(r[size:]) for r in a[:size])==delta['loss'],'Paired bins')


def result(k,cut,comparison):
    if comparison:
        d=report('compare-'+k,'compare.py calibration-session.json calibration-archive.json result-'+k+'.json')
        arms={'primary','archive','consensus'}
        check(d['thresholds']==cut,'Thresholds')
    else:
        d=report('result-'+k,'dev.json fit.json weights.json evaluate.py ../path_align/result-'+k+'.json')
        arms={'primary','fixed','immediate'}
        check(d['threshold']==cut,'Confidence')
        prev=d['groups']['all']['scores']['previous']
        a=d['diagnosis']
        check(sum(r['marks'] for r in a.values())==691 and a['correct']['marks']==prev['pass5']
              and a['floor']['marks']==691-prev['floor_count'],'Diagnosis')
        for r in a.values():
            check(0<=r['correct3']<=r['correct5']<=r['accepted']<=r['marks']
                  and 0<=r['enabled']<=r['marks'],'Reliability')
    c=d['counts']
    check(d['mode']==k and c['walks']==c['cuts']==63 and c['ticks']==56533,'Coverage')
    groups=d['groups']
    refs=read('../path_align/result-'+k)['groups']
    check(set(groups)==set(refs) and all(g['scores']['previous']==refs[tag]['scores']['previous']
          for tag,g in groups.items()),'Reference')
    if comparison and cut['session']==2.:
        check(all(g['scores']['primary']==g['scores']['previous'] for g in groups.values()),'Disabled')
    cross(d)
    sizes=dict(all=691,multi=475,single=216,changed=98,hand_protocol=260,below_zero=20)
    windows=set(groups)-set(sizes)
    check(set(sizes)<=set(groups) and groups['all']['routes']==25
          and windows and windows<={'fresh','fading','silent'},'Group coverage')
    for tag,g in groups.items():
        b=g['scores']['previous']
        check(set(g['delta'])==arms and set(g['scores'])==arms|{'previous'}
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


def coverage():
    from same_field.verify import verify as field_verify
    summary=read('../same_field/comparison')
    for tag in ('session','route'):
        field_verify(tag)
        baseline=read('../same_field/'+tag)['total']
        for n in ('3','5'):
            check(sum(r[tag+n] for r in summary['groups'].values())
                  ==summary['total'][tag+n]==baseline['base_pass'+n],'Survey comparison')
        for c in summary['groups'].values():
            check(c['marks']==sum(c[q+'5'] for q in ('only_session','only_route','both','neither')),
                  'Session breakdown')
    a=read('../field_source/archive')['results']['train']['all']
    b=read('../field_source/session')['all']
    check(a['n']==b['n']==4032 and a['smooth']==1509 and b['smooth']==3403
          and a['physical']==1860 and b['physical']==4032,'Reference coverage')
    data=report('availability','availability.py ../timing_guard/audit.json')
    observed=read('../timing_guard/audit')['counts']
    check(data['counts']['no_heading']==observed['ahrs_empty'] and
          data['counts']['no_pressure']==observed['p_missing'] and
          data['counts']['no_start']==observed['p_start_missing'],'Sensor totals')
    for k in MODES:
        s=read('result-'+k)['groups']['all']['scores']['previous']
        for cond in ('heading','pressure','start_pressure','gps_10s'):
            parts=data['parts'][k]
            d=Counter(parts[cond+'_present'])+Counter(parts[cond+'_absent'])
            check(d['marks']==691 and d['pass3']==s['pass3'] and d['pass5']==s['pass5']
                  and d['floor_error']==691-s['floor_count'] and d['horizontal_error']==s['wrong_xy_only']
                  and d['changed']==98,'Sensor groups')


def verify():
    coverage()
    inputs()
    conf=training()
    cuts={k:calibration(k,n) for k,n in [('archive',1509),('session',3727)]}
    for mode in MODES:
        result(mode,conf,False)
        result(mode,cuts,True)
    for folder in ('same_field','inertial_shift','stride_calibration','field_source','timing_guard'):
        for file in sorted((HERE.parent/folder).glob('*.json')):
            sources(read('../'+folder+'/'+file.stem),file.parent)
    print('Verified site exclusion counts, model banks, thresholds, eight paired screens and source hashes.')


if __name__=='__main__':
    verify()
