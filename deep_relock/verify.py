"""Audit the public aggregates without access to the trajectory files."""
from collections import Counter
from field16.verify import sources
from corridor_posterior.verify import verify_scores
from . import read,check,HERE

ARMS=('previous','weak','sustained','aligned')
LAYERS=('inertial','arrival','hybrid','response')


def partition(v):
    n=v['over10']
    check(0<=n<=v['points']-v['hits'] and n==v['ahead']+v['behind']+v['sideways']+v['unclear']
          and n==v['earlier']+v['later']+v['both']+v['neither']
          and 0<=v['repeated']+v['from_hit']<=n and 0<=v['stale']<=min(n,v['gap']),'Diagnosis')


def verify():
    frozen=read('freeze')
    data=read('scores')
    both=read('joint')
    for doc in (frozen,data,both):
        sources(doc,HERE)
    check(frozen['walks']==frozen['cuts']==9 and frozen['train']==25 and len(frozen['index'])==64,
          'Freezing')
    verify_scores(data['scores'],607,9,14739,ARMS,('reversed','other'))
    groups=data['audit']
    overall=data['scores']['groups']['all']
    a=overall['previous']
    check((a['pass3'],a['pass5'],a['floor'],a['missing'])==(389,501,585,2)
          and groups['all']['previous']['over10']==33,'Reference')
    for k in ARMS:
        for m in groups.values():
            v=m[k]
            partition(v)
            check(m['previous']['over10']==v['over10']-v['introduced']+v['recovered']+v['reduced'],
                  'Flow')
        c=groups['all'][k]
        for g in (('CAR','UJITI','UJIUB'),('gyro','no_gyro')):
            check(sum((Counter(groups[j][k]) for j in g),Counter())==Counter(c),'Subtotals')
        check(c['hits']==overall[k]['pass5'],'Metric')
    q=both['results']
    check(set(q)=={k+'_'+f for k in ARMS for f in LAYERS},'Complete factorial')
    for h in ARMS:
        for f in LAYERS:
            x=q[h+'_'+f]
            check(x['walks']==9 and x['points']==607 and x['missing']==2 and
                  x['horizontal5']==overall[h]['horizontal5'] and x['floor']==q['previous_'+f]['floor']
                  and x['pass5']==501+x['gained']-x['lost'] and x['pass3']<=x['pass5']<=x['floor']
                  and x['wrong_xy']+x['pass5']==x['floor'] and x['over10']<=x['wrong_xy']
                  and x['change3']<=x['change5']<=x['change_floor']<=x['change']==39
                  and x['paired']['routes']==5,'Combined view')
            if f=='inertial':
                check(all(x[j]==v for j,v in overall[h].items()),'Changed baseline')
    return {k:q[k]['pass5'] for k in ('previous_inertial','sustained_response')}


if __name__=='__main__':
    print(verify())
