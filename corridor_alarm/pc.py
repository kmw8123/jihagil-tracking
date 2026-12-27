"""Aggregate only. Scene data, coordinates and route names remain local."""
from pathlib import Path
import argparse
from map_filter.evaluate import stamp,read,save,require
from horizon_policy.pc import numbers
HERE=Path(__file__).resolve().parent


def entry(q):
    require(q['synthetic'] is True and q['fieldVerified'] is False and q['appChanged'] is False
            and q['accepted']==q['before'],'Unsupported entry promotion')
    s=numbers(q['accepted'],'origins started moving blocked ticks')
    require(s['started']==4*s['origins']==408 and s['moving']==404,'Entry baseline')
    main=numbers(q['before23'],'n pass paid rides eachStep direct recovery')
    require(main['n']==main['pass']==main['paid']==23,'Entry replay')
    option=q['rejected']
    extra=[b-a for a,b in zip(option['before']['blocked'],option['after']['blocked'],strict=True)]
    require(max(extra)>0 and min(extra)<0 and option['directApproachPass']==0,'Counterexample absent')
    return dict(accepted=s,remaining=s['started']-s['moving'],baseline=main,
          rejected=dict(netBlocks=sum(extra),worstDirection=max(extra),
                  wouldMove=option['projectedFixedIfApplied']['moving'],
                  tested=option['menus']['n'],passed=option['menus']['pass']))


def landing(q):
    require(q['scope']=='pairedOfflineDisplayOnly' and q['fieldTests']==q['productionChanges']==0,
            'Unverified field data')
    report={}
    geometry=q['geometry']
    report['geometry']=numbers(geometry,'stations regions candidateCells checkedIncludingNeighbours '
                                       'coveredSegmentsInBoth')
    segments=numbers(q['directedBoundary'],'cells axial diagonal before after newWrong newFlat')
    movement=numbers(q['movement'],'steps ordinary return over65 gateChanges newStepFreeCrossings')
    require(movement['steps']==movement['ordinary']==movement['return']==segments['axial']+segments['diagonal']
            and movement['gateChanges']==movement['newStepFreeCrossings']==0,'Geometry checks')
    report.update(directions=segments,movement=movement)
    for k,n in [('ordinary',82),('lift',74)]:
        s=numbers(q[k],'menus steps gates rides arrivals affected previousUnknown extraUnknown totalUnknown '
                       'newWrong newFlat before after')
        require(s['menus']==n==s['gates']==s['arrivals'] and s['newWrong']==s['newFlat']==0 and
                s['previousUnknown']+s['extraUnknown']==s['totalUnknown'],'Menu replay')
        require((s['rides']==0)==(k=='ordinary'),'Movement mode')
        report[k]=s
    s=report['ordinary']
    allq=q['full102CarriedForward']
    reasons=numbers(allq['reasons'],'seoulRebuilt largeRise incompleteFace branchOrNoDrop')
    require(sum(reasons.values())==allq['after'] and
            allq['before']-allq['after']==s['before']-s['after'],'Carry-forward')
    report.update(residual=reasons,ordinary102=numbers(allq,'before after'))
    return report


def reader(q):
    require(q['release'] is False and q['fieldVerified'] is False and
            q['verifiedAdded']==q['newLinks']==0 and q['independentReaderGeometries']==1 and
            q['ordinaryUnchanged']==15,'Reader scope')
    checks=numbers(q,'studyMenus independentReaderGeometries adjustedGridSamples ordinaryUnchanged '
                     'verifiedLocalTicks rejectedAblations newLinks verifiedAdded')
    rows=[]
    for raw in q['rows']:
        d=numbers(raw,'diameterMm studyMenus arrived detour reverse reentry rolling paidForward '
                      'rollingImmediateReversal originalDisplayed preservedDisplayed driftRecovered')
        mm=d['diameterMm']
        require(all(d[k]==4 for k in ['studyMenus','arrived','detour','reverse','reentry','rolling',
                    'paidForward','preservedDisplayed']) and not d['rollingImmediateReversal'],'Reader replay')
        a,b=([v for v in q[tag] if v['mm']==mm] for tag in ['directBefore','directAfter'])
        require(len(a)==len(b)==4 and {v['id'] for v in a}=={v['id'] for v in b}
                and sum(v['badEdges'] for v in b)==0,'Unpaired direct edges')
        d['priorCollisionRoutes']=sum(v['badEdges']>0 for v in a)
        d['minClearanceDiameterMicrons']=int(min(v['minDiameterMm'] for v in b)*1000)
        require(d['minClearanceDiameterMicrons']>=mm*1000,'Not enough clearance')
        rows.append(d)
    require(sorted(d['diameterMm'] for d in rows)==[505,520],'Sweep')
    return dict(checks=checks,conditions=rows)


def run(root):
    tables={}
    hashes={}
    for k,fn in [('entry-precision',entry),('landing-step',landing),('reader-curve',reader)]:
        path=root/k/'summary.json'
        hashes[k]=stamp(path)
        tables[k]=fn(read(path))
        require(hashes[k]==stamp(path),'Source drift')
    return dict(synthetic=True,fieldVerified=False,deployed=False,released=0,
                source=hashes,results=tables)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    d=run(parser.parse_args().root)
    save(HERE/'pc.json',d)
    print('Sites',len(d['results']),'new verified',d['released'])
