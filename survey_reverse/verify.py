"""Offline verification of paired direction augmentation and floor-only ablation."""
from field16.verify import sources
from corridor_posterior.verify import verify_scores
from . import SITES,HERE,check,read

EXTRA=('CAR','UJITI','UJIUB')


def verified(k,names):
    d=read(k)
    check(set(names.split())<=set(d['source']),'Missing sources')
    sources(d,HERE)
    return d


def verify():
    for mode in ('research','external'):
        extra=mode=='external'
        n,walks,ticks=(607,9,14739) if extra else (691,63,56533)
        parts=('other','reversed') if extra else SITES
        d=verified('fit-'+mode,'train.py PLAN.md ../motion_radius/learn.py ../station_radius/network.py')
        prior=read('../moving_grid/external' if extra else '../motion_radius/fit-research')
        check(set(d['sites'])==set(EXTRA if extra else SITES),'Survey scope')
        for s,r in d['sites'].items():
            v=prior['sites'][s]
            check(r['walks']==v['n' if extra else 'records'] and r['used']==v['used']
                  and r['epochs']==24 and r['samples']==v['frames'] and len(r['weights'])==64
                  and .45<r['flipped']/(r['samples']*24)<.55,'Train count')
        q=verified('freeze-'+mode,'replay.py fit-'+mode+'.json ../walk_graph/filter.py')
        check(q['counts']==dict(walks=walks,ticks=ticks,cuts=walks*2,missing=13 if extra else 0),'Replay')
        s=verified('scores-'+mode,'score.py freeze-'+mode+'.json')
        f=verified('fusion-'+mode,'FUSION.md fusion.py freeze-'+mode+'.json')
        x=verified('cross-'+mode,'COMBO.md cross.py fusion-'+mode+'.json ../altitude_transfer/aggregate.json')
        verify_scores(s,n,walks,ticks,('previous','augmented','blend'),parts)
        verify_scores(f,n,walks,ticks,('previous','agree','follow','screen'),parts)
        check(s['groups']['all']['previous']['pass5']==(357 if extra else 633)
              and f['groups']['all']['previous']['pass5']==(357 if extra else 661),'Wrong comparison')
        check(set(x['groups'])==({'original','altitude'} if extra else {'original'}),'Wrong levels')
        for name,d in x['groups'].items():
            verify_scores(d,n,walks,ticks,('previous','ordinary','augmented','blend','damp'),parts)
            for g,a in d['groups'].items():
                if name=='original':
                    check(a['augmented']==f['groups'][g]['follow'],'Direction controls')
                else:
                    for k,v in a.items():
                        for t in ('missing','horizontal5','median','p90','mean','rmse'):
                            check(v[t]==x['groups']['original']['groups'][g][k][t],'XY changed')
    matched=verified('matched','matched.py pair.py cross-research.json cross-external.json')
    for mode,x in matched['groups'].items():
        extra=mode=='external'
        verify_scores(x['scores'],607 if extra else 691,9 if extra else 63,14739 if extra else 56533,
                      ('previous','ordinary','augmented','blend','damp'),('other','reversed') if extra else SITES)
        if extra:
            check(x['scores']==read('cross-external')['groups']['original'],'External control')
        pos=x['displacements']
        check(set(pos)=={'near','middle','distant','missing'},'Correction ranges')
        r=x['scores']['groups']['all']['augmented']
        for q,t in [('n','points'),('joint5_gain','gained'),('joint5_loss','lost'),
                    ('floor_new','floor'),('joint5_new','pass5'),('joint3_new','pass3')]:
            check(sum(v[q] for v in pos.values())==r[t],'Correction totals')
    pair=verified('pair','cross-external.json pair.py')
    d=pair['groups']
    a=d['all']
    check((a['n'],a['invalid'],a['joint5_old'],a['joint5_new'],a['joint3_new'],a['floor_new'])
              ==(607,2,357,441,327,543) and pair['paired']['recovered']==84,'External combined scores')
    for k in ('joint3','joint5','floor'):
        for v in d.values():
            check(v[k+'_old']+v[k+'_gain']-v[k+'_loss']==v[k+'_new']<=v['n']-v['invalid'],'Counts')
    for p,q in [('change','same'),('gyro','no_gyro'),('reversed','other')]:
        check(all(d[p][k]+d[q][k]==v for k,v in a.items()),'Disjoint split')
    return True


if __name__=='__main__':
    verify()
    print('Verified eight direction models, controls, missing data and paired improvements')
