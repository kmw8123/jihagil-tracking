"""Check aggregate consistency and source digests without accessing private inputs."""
from math import isfinite
from . import read,check,hashes
from .parity import METRICS
from grid_mobile.verify import verify as previous_verify

COVERAGE={'research':(13978064,150,319,8),'external':(4290264,106,0,0)}
MISMATCH='different_signal different_stack different_aux different_frozen'.split()
COUNTS='walks ticks windows unmapped changed no_signal cells matrix_values aux_values zero_support empty'.split()


def latency(x):
    check(set(x)==set(METRICS),'Latency metrics')
    for k,a in x.items():
        check(set(a)=={'p50','p95','p99','max'} and all(isfinite(v) for v in a.values())
              and 0<=a['p50']<=a['p95']<=a['p99']<=a['max'],'Latency distribution')
    check(all(x['history'][p]<=x['through_candidates'][p] for p in x['history']),'Latency range')


def verify(report=None):
    d=read('parity') if report is None else report
    previous_verify()
    check(set(d)=={'groups','source','latency_ms'} and d['source']==hashes(),'Changed source')
    latency(d['latency_ms'])
    prior=read('../grid_mobile/parity')['groups']
    check(set(d['groups'])==set(prior),'Unexpected schedules')
    for name,g in d['groups'].items():
        c=g['counts']
        old=prior[name]['counts']
        check(set(g)=={'counts','max_abs','latency_ms'} and set(c)==set(COUNTS+MISMATCH),
              'Unexpected aggregates')
        latency(g['latency_ms'])
        check(all(type(v) is int and v>=0 for v in c.values()),'Invalid counts')
        check(all(c[k]==old[k] for k in ('walks','ticks','windows','unmapped','empty')),
              'Unexpected sample counts')
        check((c['cells'],c['changed'],c['no_signal'],c['zero_support'])==COVERAGE[name],
              'Unexpected evidence profile')
        mapped=c['windows']-c['unmapped']
        check(c['cells']>=mapped and c['matrix_values']==8*c['cells']
              and c['aux_values']==5*mapped and c['zero_support']<=c['empty']-c['unmapped']
              and c['no_signal']<=c['windows'] and c['changed']<=c['windows'],'Grid totals')
        check(g['max_abs']==dict(matrices=0.,aux=0.) and not any(c[k] for k in MISMATCH),
              'Value or candidate disagreement')
    return {k:sum(g['counts'][k] for g in d['groups'].values()) for k in COUNTS+MISMATCH}


if __name__=='__main__':
    print(verify())
