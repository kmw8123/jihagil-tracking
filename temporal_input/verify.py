"""Source and aggregate checks. No development caches or numerical libraries required."""
from . import MODES,check,read,hashes
from .parity import LIMITS

GRID_COUNTS=set('candidates features different_mask different_location different_feature '
                'different_bits different_rival nonidentical_floats'.split())


def verify(report=None):
    d=read('parity') if report is None else report
    check(set(d)=={'source','tolerances','groups'} and d['source']==hashes(),'Unverified code')
    check(d['tolerances']==LIMITS and set(d['groups'])==set(MODES),'Comparison settings')
    prior=read('../temporal_live/parity')['groups']
    for mode in MODES:
        group=d['groups'][mode]
        c=group['counts']
        m=group['max_abs']
        old=prior[mode]['counts']
        check(set(group)=={'counts','max_abs'} and set(c)==set(old)|GRID_COUNTS
              and set(m)==set(LIMITS),'Unexpected aggregate')
        check(all(type(v) is int and v>=0 for v in c.values()) and
              all(0<=v<=LIMITS[k] for k,v in m.items()),'Bad counts or numerical bounds')
        check(all(c[k]==old[k] for k in ('walks','ticks','missing','windows','valid','heads',
              'empty','over')),'Unexpected sample counts')
        check(c['candidates']==13*c['windows'] and c['features']==16*28*c['candidates']
              and c['nonidentical_floats']<=c['features'],'Candidate counts')
        check(not any(c[k] for k in ('different_mask','different_location','different_feature',
              'different_bits','different_rival')),'Evidence mismatch')
        check(c['different_vote']<=c['different_index']<=c['windows'] and
              c['different_threshold']==c['different_vote']==c['different_position']==0,
              'Threshold or display regression')
    return {k:sum(g['counts'][k] for g in d['groups'].values()) for k in
            ('walks','ticks','windows','candidates','features','nonidentical_floats',
             'different_index','different_vote','different_threshold','different_position')}


if __name__=='__main__':
    print(verify())
