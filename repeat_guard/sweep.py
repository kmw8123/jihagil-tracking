"""Check the isolated Seoul tests. Keep route coordinates and event traces local."""
from collections import Counter
from pathlib import Path
import argparse
from horizon_policy.pc import numbers
from map_filter.evaluate import require,stamp,read,save
HERE=Path(__file__).resolve().parent


def audit(root):
    sources={p:stamp(root/p) for p in ('summary.json','delay/causes.json')}
    s=read(root/'summary.json')
    require(s['synthetic'] is True and all(s[k] is False for k in
             ['fieldVerified','deployed','adopted']),'Unexpected deployment')
    static=numbers(s['static'],'requests open blocked unique uniqueOpen')
    require(static['requests']==static['open']+static['blocked']==11,'Old requests')
    fixed=numbers(s['registeredFixed'],'started moving')
    local={k:numbers(s['seoul'][k],'started moving blocked') for k in ['old','both','after']}
    require(fixed['started']-fixed['moving']==4 and all(x['started']==96 for x in local.values()),
            'Fixed inputs')
    oracle=numbers(s['bodyOracle'],'addedPositions distinctSegments failed')
    require(oracle['failed']==0 and s['bodyOracle']['minimumWallMm']>=200 and
            s['bodyOracle']['minimumEdgeMm']>=200,'Footprint')
    pair=numbers(s['openPairCheck'],'bothEndsButBlocked mismatch reverseMismatch clear')
    require(pair['bothEndsButBlocked'] and not pair['mismatch'] and not pair['reverseMismatch'],'Oracle')
    menus=numbers(s['replay'],'menus normal elevator detourRolling probe')
    require(menus['normal']+menus['elevator']==menus['detourRolling']==menus['menus']==15 and
            menus['probe']==menus['menus']*72,'Replay')
    a=s['allMenus']
    summary={k:numbers(a[k],'attempts held firstHalf stuck forwardMm driftMm full short')
             for k in ['pre','same','new']}
    for x in summary.values():
        # Held is a separate stop measure. Full and short compare projected
        # progress with 100% and 50% of the request, leaving a middle band.
        require(x['full']+x['short']<=x['attempts']==1474560 and
                x['held']<=x['short'],'Attempts')
    require(a['postDetached']==a['postRejoined']==a['postReplanned']>0,'Rejoin')
    rows=read(root/'delay/causes.json')
    require(len(rows)==2 and set(r['mode'] for r in rows)=={'normal','elevator'},'Modes')
    bad=Counter()
    for r in rows:
        z=s['modes'][r['mode']]
        tests=r['rows']
        require(len(tests)==len(s['seeds'])==8,'Seeds')
        require([t['now']-t['prior'] for t in tests]==z['vsSame']['bySeed'],'Per-seed baseline')
        for t in tests:
            require(t['now']==t['common']+t['newHeld'] and
                    t['prior']==t['common']+t['freed'],'Paired counts')
            q=numbers(t,'freed newHeld outside guard detachedMissing detachedGeometry legacy')
            require(sum(q.values())-q['freed']==2*q['newHeld'],'Cause counts')
            if t['now']>t['prior']:
                bad.update(q)
                bad.update(groups=1)
    require(bad['groups']==sum(x['vsSame']['heldUp'] for x in s['modes'].values()),'Regressions')
    return dict(source=sources,static=static,registered=fixed,local=local,oracle=oracle,pairs=pair,
                menus=menus,allMenus=summary,rejoined=a['postRejoined'],worse=bad,
                synthetic=True,deployed=False,fieldVerified=False,adopted=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    r=audit(parser.parse_args().root)
    save(HERE/'sweep.json',r)
    print(r['worse'])
