"""Verify the three isolated app checks, exporting only counts and model dimensions."""
import argparse
from pathlib import Path
from map_filter.evaluate import read,stamp,require,save
from horizon_policy.pc import numbers

HERE=Path(__file__).resolve().parent


def guard(s):
    require(s['test']=='PC offscreen DOM + WebGL synthetic replay' and s['cases']==1 and
            all(s[k] is False for k in ('hardwareKeyboard','fieldVerified','deployed','sourceChanged')),
            'Isolated renderer replay only')
    t=numbers(s['trigger'],'ms limitMM peakGridDeltaMM netMM')
    require(s['trigger']['oneFrame'] is True and t['ms']==50 and t['netMM']==0 and
            t['peakGridDeltaMM']>t['limitMM'],'Hidden interior crossing')
    before=s['original']
    after=s['candidate']
    heights=before['attemptGridMM']
    require(len(heights)==3 and heights[0]==heights[2] and
            abs(heights[1]-heights[0])==t['peakGridDeltaMM'] and after['attemptGridMM']==heights[:2],
            'Attempted grid sequence')
    q=numbers(after,'travelMM totalVectors totalLiftBoards paidEntryTransitions')
    require(before['travelMM']==360 and not q['travelMM'] and after['arrived'] is True and
            q['paidEntryTransitions']==1 and q['totalLiftBoards']>0 and
            q['totalVectors']>s['approach']['motionVectors']>0,'Blocked jump or failed detour')
    require(all(min(p.values())>0 for p in s['avatarPixels'].values()),'Avatar visibility')
    return dict(cases=1,trigger=t,beforeMM=before['travelMM'],after=q,arrived=True)


def support(s):
    require(s['operatingMapChanged'] is False and s['fieldVerified'] is False and
            s['releasedRoutes']==0 and s['studyMenus']==4,'Research ramp only')
    gap=s['platformGapMm']
    require(type(gap) in (int,float) and 0<gap<100 and len(s['upper'])==3 and
            all(abs(x[k]['exact']['mm']-gap)<.01 for x in s['upper'] for k in ('source','screen')),
            'Source and screen continuity')
    rows=[]
    for width in [505,520]:
        replay={x['mode']:x for x in s['replays'] if x['diameterMm']==width}
        r=numbers(replay['ramp'],'removed attempts direct detours paid rides rejected')
        z=numbers(replay['strict'],'attempts direct detours paid rides rejected')
        require(r['attempts']==z['attempts']==r['direct']==r['paid']==r['detours']==z['rejected']==4
                and z['direct']==z['paid']==z['detours']==z['rides']==r['rides']==r['rejected']==0,
                'Incomplete series or unsupported route')
        y,=[x for x in s['contactAlignmentAgainstRenderedMesh']
            if x['diameterMm']==width and x['mode']=='ramp']
        h=numbers(y,'n renderedBefore supported renderedAfter unconfirmed')
        require(h['renderedBefore']<h['renderedAfter']==h['supported']==h['n']-h['unconfirmed']
                and h['unconfirmed']>0 and y['sameOutputAtMm']==[25,45,65],'Unconfirmed floor')
        rows.append(dict(width=width,ramp=r,strict=z,height=h))
    return dict(menus=4,gapMm=gap,checks=rows,released=0)


def exit_checks(s):
    require(all(s[k] is False for k in ('adopted','fieldVerified','applicationChanged')),
            'Rejected marker')
    old=numbers(s['baselineFixed'],'started moving')
    modes=numbers(s['navigation']['modes'],'normal elevator')
    n=numbers(s['navigation'],'tested shared unaffectedIdentical candidateRuns directDetourRollingPassed')
    require(n['tested']==sum(modes.values())==n['candidateRuns']==n['directDetourRollingPassed']
            ==n['shared']+n['unaffectedIdentical']==171,'Menu regression')
    a=s['axes']
    reverse=[a[k]['blocked'][2] for k in ('initial','point','both')]
    require(not a['pointPass'] and not a['bothPass'] and a['initial']['moving']==a['onlyFloor']['moving']==3
            and a['point']['moving']==a['both']['moving']==4 and reverse[1]>reverse[2]>reverse[0],
            'One fixed direction regressed')
    d=s['diagnostics']
    require(d['initial']['request']['category']=={'outside':a['initial']['blocked'][0]} and
            d['both']['cell']['category']=={'clearance':reverse[2]},'Boundary mechanism')
    q=s['controls']['both']
    r=numbers(q['random'],'attempts held firstHalf stuck')
    require(r['firstHalf']==s['uniqueRandomInputs']*n['shared'] and r['stuck']==0 and
            q['passExcludingAxes']<n['shared'],'Controls or additional seed')
    return dict(fixed=old,menus=n,modes=modes,reverse=reverse,
                outside=a['initial']['blocked'][0],edgeMm=s['marker']['old_edge_mm'],
                addedCells=s['surface']['inserted'],random=r,otherFailures=n['shared']-q['passExcludingAxes'],
                adopted=False)


def audit(root):
    reports={}
    digests={}
    for key,folder,check in [('renderer','guard-ui',guard),('support','support',support),
                             ('entry','exit-proof',exit_checks)]:
        p=root/folder/'summary.json'
        digests[key]=stamp(p)
        reports[key]=check(read(p))
        require(stamp(p)==digests[key],'Changed input')
    return dict(synthetic=True,deployed=False,fieldVerified=False,source=digests,**reports)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    report=audit(parser.parse_args().root)
    save(HERE/'pc.json',report)
    print(report['entry']['fixed'],report['renderer']['cases'],report['support']['released'])
