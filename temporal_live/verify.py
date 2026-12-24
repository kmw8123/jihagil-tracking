"""Validate aggregate replay counts and provenance, separately report numerical drift."""
from . import MODES,HEAD_ATOL,DISPLAY_ATOL,hashes,read,check


def verify(d=None):
    d=read('parity') if d is None else d
    check(set(d)=={'source','head_atol','display_atol_m','groups'} and
          d['source']==hashes() and d['head_atol']==HEAD_ATOL and
          d['display_atol_m']==DISPLAY_ATOL,'Outdated report')
    check(set(d['groups'])==set(MODES),'Incomplete schedules')
    frozen=read('../temporal_vote/freeze')['totals']
    for mode,row in d['groups'].items():
        c=row['counts']
        m=row['max_abs']
        check(set(row)=={'counts','max_abs'} and set(m)=={'head','position'},'Unexpected report')
        check(set(c)==set('walks ticks missing windows valid heads empty over different_index '
                          'different_threshold different_vote different_position'.split()) and
              all(type(x) is int and x>=0 for x in c.values()),'Bad counters')
        check((c['walks'],c['ticks'])==((63,56533) if mode=='research' else (9,14739))
              and all(c[k]==frozen[mode][k] for k in ('walks','ticks','missing')),'Wrong streams')
        check(c['ticks']<=2*c['windows']<=c['ticks']+c['walks']
              and 0<c['valid']<=13*(c['windows']-c['empty'])
              and c['heads']==3*c['valid'] and c['over']<=c['windows']-c['empty']
              and c['different_vote']<=c['different_index']<=c['windows']
              and c['different_threshold']<=c['windows']
              and c['different_position']<=c['ticks']-c['missing'],'Count inconsistency')
        check(0<=m['head']<=HEAD_ATOL and 0<=m['position']<float('inf')
              and (m['position']>DISPLAY_ATOL)==bool(c['different_position']),'Reported errors')
    return {k:sum(row['counts'][k] for row in d['groups'].values()) for k in
            ('ticks','windows','valid','different_index','different_threshold',
             'different_vote','different_position')}


if __name__=='__main__':
    print(verify())
