"""Offline consistency checks, without sensor files or numerical packages."""
from . import source,read,check,MODES


def subtotal(d,n,*keys):
    a=[d[k] for k in keys]
    check(all(type(v) is int and v>=0 for v in a) and sum(a)==n,'Subtotal '+','.join(keys))


def decomposition(d,n,outside):
    check(d['n']==n and d['positions']['error']['outside']==outside,'Error count')
    subtotal(d['largest_along_residual'],n,'inherited','motion','correction','tied')
    for p in d['positions'].values():
        check(0<=p['outside']<=n and 0<=p['closer']+p['farther']<=n,'Component counts')
    check(d['previous_hit']+d['prior_floor_wrong']<=n,'Previous marker')


def verify(doc):
    check(doc['source']==source(),'Changed source')
    check((doc['walks'],doc['routes'],doc['ticks'])==(63,25,56533),'Development coverage')
    check(set(doc['modes'])==set(MODES),'Mode')
    refs=read('../history_rank/metrics')['modes']
    for mode,g in doc['modes'].items():
        ref=refs[mode]
        primary=ref['primary']
        r=ref['scores'][primary]
        target={'all':(r['references'],r['floor_count'],r['pass5'])}
        for subset in ('multi','single'):
            c=ref['groups'][subset+'_level']
            target[subset]=(c['n'],c['levels'],c['pass5'][primary])
        for group,(total,right,hits) in target.items():
            row=g[group]
            out=row['outside']
            n=right-hits
            check((row['n'],row['floor'],row['pass5'],out['n'])==(total,right,hits,n),'Prior mismatch')
            axes=out['axes']
            for a in axes.values():
                subtotal(a,a['n'],'behind','ahead','side','tie')
                subtotal(a,a['n'],'parallel_only5','side_only5','both5','neither5')
                check(a['n']<=n,'Sample size')
            stable=axes['chord']['n']
            subtotal(out,n-stable,'change','short')
            check(axes['transition']['n']+out['short_change']==out['change'],'Floor changes')
            subtotal(out,n-axes['recent']['n'],'history_short','low_motion')
            check(axes['straight']['n']+out['curve']==axes['recent']['n'],'Heading confidence')
            a=out['agreement']
            check(axes['common_chord']['n']==axes['common_recent']['n']==a['n']<=min(stable,axes['straight']['n']),
                  'Paired axes')
            check(0<=a['over90']<=a['over45']<=a['n'] and
                  a['changed_dominance']+a['same_category']<=a['n'],'Direction agreement')
            decomposition(out['decomposition'],n,n)
            decomposition(out['same_level_long'],stable,stable)
            decomposition(row['inside'],hits,0)
            check(row['carry_gain']==row['inside']['positions']['carry']['outside'] and
                  row['carry_loss']==n-out['decomposition']['positions']['carry']['outside'],'Paired changes')
        for k in ['n','floor','pass5','carry_gain','carry_loss']:
            check(g['all'][k]==g['multi'][k]+g['single'][k],'Level split')
    check(doc['shared_multilevel_misses']==18,'Overlap')


if __name__=='__main__':
    verify(read('aggregate'))
    print('OK - two development baselines, 691 markers each')
