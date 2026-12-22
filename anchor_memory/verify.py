"""Check the public aggregates without loading raw signals or model weights."""
import hashlib
from pathlib import Path
from collections import Counter
from signal_sequence.verify import load,check
from wall_field.verify import compare


HERE=Path(__file__).resolve().parent


def digest(k):
    return hashlib.sha256((HERE/(k+'.py')).read_bytes()).hexdigest()


def source(src,keys):
    for k in keys.split():
        check(src[k]==digest(k),'Changed '+k)


def report(name):
    return load('../anchor_memory/'+name+'.json')


def validate(d,prior):
    check(d['checks']==252 and set(d['modes'])==set(prior),'Mode counts')
    for m,v in d['modes'].items():
        compare(v)
        check(all(v['scores']['baseline'][k]==val for k,val in prior[m]['scores']['strict'].items()
                  if k!='vs_baseline'),'Previous result differs')
        for sub,n in (('hands',260),('no_pressure',144)):
            check(all(s['references']==n for s in v[sub].values()),'Subgroup denominator')
        check(sum(a['marks'] for a in v['cases'].values())==691,'Incorrect categories')
        for key,s in v['scores'].items():
            check(not v['changes'][key]['changed_ticks'] and v['strata'][key]['places']['hits']==s['pass5'],'Floor or hits')
            for what in ('gain','loss'):
                check(sum(a[key+'_'+what] for a in v['cases'].values())==s['vs_baseline']['5m'][what],'Paired comparison')


def main():
    prior=load('../sequence_match/metrics.json')
    a=report('audit')
    d=report('metrics')
    coverage=report('coverage')
    src=d['source']
    source(src,'control evaluate')
    source(src['prediction'],'predict')
    source(src['prediction']['train'],'base features train')
    source(a['source'],'base audit')
    check(coverage['source']==digest('bound') and coverage['prediction']==src['prediction'],'Source availability')
    check(a['source']['alignment']==prior['source']==src['prediction']['train']['alignment'],'Alignment')
    check(d['training']['source']==src['prediction']['train'] and d['prediction_count']==252,'Model')
    validate(d,prior['modes'])
    radio=load('metrics.json')
    for name in ('retention','blend'):
        r=report(name)
        source(r['source'],name)
        check(r['source']['core']==d['source'],'Stale guards')
        check(r['weights']==radio['training']['weights'] and r['source']['external']==radio['prediction']['source'],'Point weights')
        validate(r,prior['modes'])
    check(sum(w['rows'] for w in d['training']['counts'].values())==d['training']['rows'],'Training rows')
    check(all(w['marks']==4032 for w in d['training']['counts'].values()),'Training walks')
    for key,g in a['groups'].items():
        ct=Counter(g['count'])
        check(ct['marks']==sum(g['years'].values())==d['modes']['fast']['cases'][key]['marks'],'Attribution')
        for kind in ('screen','inertial'):
            check(sum(ct[kind+'_'+k] for k in ('length','direction','return'))==ct['marks'],'Direction breakdown')
    drops=coverage['stats']['neither']
    check(drops['total']==a['groups']['neither']['count']['marks']==21,'Subset')
    check(drops['confirmed']<=drops['strong']<=drops['reach']<=drops['chosen']<=drops['offered']<=drops['total'],'Bounds')
    print('Verified training counts, four matched screens, paired labels, causal replay and 21 failure records')


if __name__=='__main__':
    main()
