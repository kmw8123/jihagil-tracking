"""Audit complete paired sums using only repository aggregates."""
from field16.verify import check
from . import read, sources, METHODS


def verify(r=None):
    if r is None:
        r=read('results')
    check(r['source']==sources(),'Code has changed')
    ref=read('../route_transfer/combined')['modes']['research']
    data=r['results']
    total=r['total']
    check(set(data)==set(r['motion'])==set(METHODS) and
          data['original']['scores']==ref['scores'],'Changed control')
    check(total['checks']==ref['counts']['walks']==63 and
          r['routes']==ref['counts']['routes']==25 and total['ticks']==56533,'Replay scope')
    check(total['delivered']==sum(total[k] for k in ('previous_floor_or_initial','accepted','repeated'))
          and 0<=total['distinct']<=total['arrivals']<=total['windows']<=total['ticks']
          and 0<=total['updates_without_new']<=r['motion']['original']['updates']
          and 0<=total['fallback']<=total['windows']-total['distinct'],'Radio timing')
    for name,x in data.items():
        score=x['scores']
        groups=x['subsets']
        motion=r['motion'][name]
        check(motion['ticks']==total['ticks'] and motion['missing']==0 and
              0<=motion['updates']<=total['windows'],'Motion totals')
        check(score['references']==691 and score['floor_count']==685 and score['missing']==0 and
              score['pass5']==score['joint']==score['floor_count']-score['wrong_xy_only'] and
              score['wrong_floor_only']+score['wrong_both']==6 and
              score['joint_pct']==round(100*score['pass5']/691,2),'Score totals')
        for k,v in groups.items():
            check(v['prior']==data['original']['subsets'][k]['hit'] and
                  0<=v['near']<=v['hit']<=v['n'] and
                  0<=v['loss']<=v['prior'] and 0<=v['gain']<=v['n']-v['prior'] and
                  v['hit']==v['prior']+v['gain']-v['loss'],'Group totals '+k)
        check(groups['change']['n']==98 and groups['change']['hit']==score['changes_joint'],
              'First mark after transition')
        for keys in (('multi','single'),('fresh','gap'),('2018','2019','2020','2022','2025')):
            p=x['paired']['5']
            for key,n in [('n',691),('prior',657),('hit',score['pass5']),('near',score['pass3']),
                          ('gain',p['gain']),('loss',p['loss'])]:
                check(sum(groups[k][key] for k in keys)==n,'Invalid denominator '+key)
    print('Verified 63 prefix replays, 25 physical routes, 691 marks, 4 conditions, 98 changes.')


if __name__=='__main__':
    verify()
