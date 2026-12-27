"""Read local scene audit totals only. Never export node lists, traces or titles."""
from pathlib import Path
import argparse
from map_filter.evaluate import stamp,read,save,require

HERE=Path(__file__).resolve().parent


def numbers(row,keys):
    keys=keys.split()
    require(all(type(row[k]) is int and row[k]>=0 for k in keys),'Nonnegative integer totals')
    return {k:row[k] for k in keys}


def starts(s,d):
    require(s['synthetic'] is True and s['fieldAccuracy'] is None and s['appChanged'] is False
            and d['synthetic'] is True and d['fieldVerified'] is False,'Entry evidence type')
    require(s['fixed']==d['fixed'] and s['replay']==d['replay'],'Stale entry summary')
    fixed={}
    for k in ['original','strict','checked']:
        r=numbers(s['fixed'][k],'origins reachable started moving ticks blocked notGrounded unknownFloor')
        require(r['origins']==r['reachable']==102 and r['started']==4*r['origins'] and
                r['ticks']==25*r['started'] and r['moving']<=r['started'] and
                r['blocked']<=r['ticks'] and not (r['notGrounded'] or r['unknownFloor']),'Entry trial')
        fixed[k]=dict(missed=r['started']-r['moving'],**r)
    require(fixed['checked']['missed']==len(s['remaining']),'Missed directions')
    require(not any(x['accepted'] for x in s['axisRegressions']),'Regression accepted')
    q=numbers(s['replay'],'menus normal elevator changed unchanged steps detourSteps eachStep backtrack paid rides')
    require(q['menus']==q['paid']==q['normal']+q['elevator']==q['changed']+q['unchanged']==68
            and not q['backtrack'] and min(q['steps'],q['detourSteps'],q['eachStep'])>0,'Replay')
    checks=s['newMarkersOnly']
    require(checks['controls']==checks['normal']+checks['elevator']==q['changed'] and
            checks['approachMaxError_mm']==0,'Unexpected marker differences')
    probe={k:numbers(checks['probe'][k],'attempts short min_mm') for k in ('Before','After')}
    random=[{k:numbers(d[k],'paths attempts held firstHalf stuck maxStepFreeRise_mm') for k in
            ('Before','After')} for d in checks['paths'].values()]
    require(probe['Before']['attempts']==probe['After']['attempts']==q['changed']*36*2
            and len(random)==2 and all(t['Before']['paths']==t['After']['paths']==128*q['changed']
            for t in random),'Probe coverage')
    return dict(fixed=fixed,replay=q,probe=probe,random=random)


def landings(s):
    require(s['scope']=='offlineDisplayDiagnostics' and s['deviceOrFieldTests']==s['productionChanges']==0,
            'Offline runs')
    q=numbers(s['fiveReplayed'],'ordinary steps ordinaryGates ordinaryRides changedMenus newUnconfirmedVisits '
              'before after removed directedPairs newWrong newFlat flatBefore flatAfter lift liftGates '
              'liftRides liftNewUnconfirmed')
    require(q['ordinaryGates']==q['ordinary']==148 and q['lift']==q['liftGates']==122 and
            q['ordinaryRides']==q['newWrong']==q['newFlat']==0 and q['steps']>=q['newUnconfirmedVisits'],
            'Replay or elevator violation')
    b=s['full102CarriedForward']
    reasons=numbers(b['reasons'],'seoulRebuilt largeRise incompleteFace branchOrNoDrop')
    require(sum(reasons.values())==b['after'] and b['before']-b['after']==q['before']-q['after']==q['removed'],
            'Residual accounting')
    for section in ['orthogonal','diagonal']:
        require(s[section]['newWrong']==s[section]['newFlat']==0,'Layer regression')
    return dict(five=q,carriedForward=numbers(b,'before after'),residual=reasons,
                axes=numbers(s['orthogonal'],'links oneWay'),
                diagonal=numbers(s['diagonal'],'diagonals restricted unmatched'))


def passage(s):
    require(s['developmentOnly'] is True and s['fieldVerified'] is False and
            s['verifiedAdded']==s['baseline']['released']==0 and s['independentReaderGeometries']==1,
            'Unverified gate')
    gate=s['gate']
    width={k:gate[k] for k in ('bodyMm','modelOpeningMm','straightGridMm','turnMm',
                               'adjacentPostsMm','closedCrosspieceMm')}
    require(gate['adjacentAdmitted'] is False and
            all(type(x) in (int,float) and 0<x<2000 for x in width.values()) and
            width['turnMm']<width['straightGridMm']<width['modelOpeningMm']<width['bodyMm'],
            'Reader clearance')
    b=numbers(s['baseline'],'added registeredUnchanged replaySteps partialSteps')
    rows=[]
    for item in s['rows']:
        r=numbers(item,'diameterMm priorWithoutCollision arrived rejected detour rolling')
        d=item['minimumVerifiedDiameterMm']
        require(r['arrived']+r['rejected']==b['added']==4 and
                r['detour']==r['rolling']==r['arrived'],'Gate checks')
        require((r['arrived']==0 and d is None) or
                (r['arrived']>0 and type(d) in (int,float) and r['diameterMm']<=d<=width['straightGridMm']),
                'Swept clearance')
        rows.append(dict(r,verifiedMm=d))
    require([r['diameterMm'] for r in rows]==[350,400,500,505,520,550,600],'Sweep')
    return dict(width=width,rows=rows,baseline=b,verifiedAdded=0,geometries=1)


def audit(root):
    sources={}
    def take(name):
        f=root/(name+'.json')
        sources[name]=stamp(f)
        return read(f)
    entry=starts(take('entry/summary'),take('entry/verified'))
    landing=landings(take('landing/summary'))
    reader=passage(take('links/summary'))
    return dict(synthetic=True,fieldVerified=False,deployed=False,source=sources,entry=entry,
                landing=landing,reader=reader)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    report=audit(parser.parse_args().root)
    save(HERE/'pc.json',report)
    print(report['entry']['fixed']['checked']['missed'],report['landing']['carriedForward'])
