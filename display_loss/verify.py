"""Verify aggregate calibration and replay results without access to the sensor files."""
from collections import Counter
from field16.verify import sources
from math import isfinite as finite
from segment_motion.verify import pair,score
from . import HERE,FACTORS,MODES,KINDS,SITES,check,read

ARMS={'primary','unit','instant'}


def report(key,deps):
    doc=read(key)
    check(set(deps.split())<=set(doc['source']),'Missing source for '+key)
    sources(doc,HERE)
    return doc


def cache(k,train):
    doc=report(('train-' if train else 'dev-')+k,'__init__.py PLAN.md prepare.py')
    c=Counter(doc['total'])
    check(doc['training']==train and doc['mode']==k and set(doc['sites'])==set(SITES)
          and c==sum(map(Counter,doc['sites'].values()),Counter()),'Cache breakdown')
    check((c['walks'],c['ticks'],c['cuts'])==((311,139021,5) if train else (63,56533,63))
          and 0<c['candidates']<=10*c['ticks'],'Cache count')
    if train:
        check((c['marks'],c['eligible'])==(4032,3958),'Training markers')


def training():
    for k in KINDS:
        cache(k,True)
    deps='PLAN.md __init__.py prepare.py fit.py network.py screen.py train-phone.json train-research.json'
    w=report('weights',deps)
    f=report('fit',deps+' weights.json')
    model=w['model']
    check(set(model)=={'w','b','head','intercept'} and len(model['w'])==37,'Shape')
    for row in model['w']+[model['b'],model['head']]:
        check(len(row)==12 and all(map(finite,row)),'Hidden parameters')
    check(len(model['intercept'])==1 and finite(model['intercept'][0]),'Intercept')
    check(f['seed']==714277 and f['epochs']==7 and set(f['history'])==set(SITES)|{'all'}
          and all(len(a)==7 and all(map(finite,a)) for a in f['history'].values()),'Schedule')
    old=read('../future_risk/held')['total']
    for k in KINDS:
        folds=f['folds'][k]
        check(set(folds)==set(SITES),'Folds')
        for scale in map(str,FACTORS):
            total=Counter(f['totals'][k][scale])
            check(total==sum((Counter(b[scale]) for b in folds.values()),Counter())
                  and (total['marks'],total['walks'],total['ticks'])==(4032,311,139021),'Totals')
            for fold in folds.values():
                row=Counter(fold[scale])
                check(row['pass5']==fold['0.0']['pass5']+row['gain']-row['loss']
                      and 0<=row['pass3']<=row['pass5']<=row['marks'],'Fold scores')
        check(all(f['totals'][k]['0.0'][m]==old[k][m] for m in ('marks','pass3','pass5')),'Base')
    def key(factor):
        cells=[f['folds'][k][s][str(factor)] for k in KINDS for s in SITES]
        return tuple(sum(sign*r[m]/r[d] for r in cells) for m,sign,d in
                     (('pass5',1,'marks'),('loss',-1,'marks'),('pass3',1,'marks'),('reverse',-1,'ticks')))+(-factor,)
    check(w['strength']==f['strength']==max(FACTORS,key=key),'Selection')
    return w['strength']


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


def result(k,strength):
    if k=='filter':
        r=report('filter_inputs','FILTER.md filter_inputs.py dev-none.json')
        c=r['total']
        check(c['ticks']==56533 and c['walks']==c['cuts']==63 and 0<c['changed']<=56533,'Filter')
        dep='filter_inputs.json result-none.json'
    else:
        cache(k,False)
        dep='dev-'+k+'.json ../path_align/result-'+k+'.json'
    d=report('result-'+k,'evaluate.py weights.json fit.json '+dep)
    check(d['mode']==k and d['strength']==strength and d['counts']==dict(walks=63,cuts=63,ticks=56533),'Mode')
    groups=d['groups']
    refs=read('result-none' if k=='filter' else '../path_align/result-'+k)['groups']
    check(set(groups)==set(refs),'Group names')
    for tag,g in groups.items():
        b=g['scores']['previous']
        ref=refs[tag]['scores']['previous']
        check((b==ref if k!='filter' else b['floor_count']==ref['floor_count']),'Control')
        if strength==1.:
            check(g['scores']['primary']==g['scores']['unit'],'Unit scale')
    cross(d)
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
    strength=training()
    for k in (*MODES,'filter'):
        result(k,strength)
    p=report('parity','stream.mjs parity.py weights.json')
    check(p['strength']==strength,'Parity model')
    for folder in ('carry_cap','baseline_shift','matched_prior'):
        for path in sorted((HERE.parent/folder).glob('*.json')):
            sources(read('../'+folder+'/'+path.stem),path.parent)
    print('Verified selection, paired scores, error transitions, and source hashes.')


if __name__=='__main__':
    verify()
