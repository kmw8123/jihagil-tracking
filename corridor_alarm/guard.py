"""Independent PC navigation checks. Never count an isolated kernel as a deployed app."""
from pathlib import Path
import argparse
from .pc import HERE,numbers,read,stamp,save,require


def witness(w):
    d=w['witness']
    heights=d['heights']
    peak=max(abs(b-a) for a,b in zip(heights,heights[1:]))
    require(abs(heights[-1]-heights[0])==d['netRise']==0 and peak==d['peakStep']>65,
            'No hidden step')
    require(d['blockedAfter'] and d['goalOnReplan'] and d['recovered'] and
            w['reachedThroughControl']==1,'Unverified trigger')
    return dict(peakMm=peak,netMm=d['netRise'],blocked=True,recovered=True)


def collect(root):
    fixed=root/'landing-step'/'guard-summary.json'
    extra=root/'guard-all'/'extra.json'
    first=read(fixed)['app']
    more=read(extra)
    require(more['scope']=='appSourcesInMemory' and more['field'] is False and
            more['released'] is False and more['frozen']==first['digests'],'Engine')
    base=set(first['inputsAndStepComparison'])
    rest={m['id'] for m in more['inputs']}
    require(len(base)==more['elsewhere']==3 and len(rest)==len(more['inputs'])==more['stations']==99
            and not base&rest and len(base|rest)==more['total']==102,'Station overlap')
    probe=numbers(first['movement'],'mapped ordinaryEqual over65 previousSurfaceAllowed guardedSurfaceAllowed '
           'previousAdvanceAllowed guardedAdvanceAllowed remainingAdvanceEqual frameTrials lowNetOvershoot '
           'localPatchedOvershoot normalFrameChange')
    require(probe['mapped']==probe['ordinaryEqual'] and not probe['normalFrameChange']
            and probe['over65']==probe['previousSurfaceAllowed'] and not probe['guardedSurfaceAllowed'],
            'Substep check')
    results={}
    for k in ['ordinary','lift']:
        a,b=first[k],more[k]
        require(a['menus']==a['arrivals']==a['gates']==a['detours']==a['recovered']==a['replayGates']
            and a['rides']==a['replayRides'],'Focused cases')
        require(b['attempts']==b['arrived']+b['failed'] and b['arrived']==b['gates']==b['reruns']
            and b['offPath']<=b['reruns'],'Additional cases')
        results[k]=dict(attempts=a['menus']+b['attempts'],arrivals=a['arrivals']+b['arrived'],
            gates=a['gates']+b['gates'],rides=a['rides']+b['lifts'],directSteps=a['steps']+b['walkSteps'],
            failed=b['failed'],diversions=a['detours']+b['offPath'],replayed=a['recovered']+b['reruns'])
    require(not results['ordinary']['rides'],'Elevator in ordinary mode')
    failed=len(more['failures'])
    regression=sum(not f['alsoBefore'] for f in more['failures'])
    require(failed==sum(v['failed'] for v in results.values()),'Failure totals')
    return dict(baseline=stamp(fixed),additional=stamp(extra),witness=witness(first['sindorim']),
             synthetic=True,deployed=False,fieldVerified=False,stations=102,probes=probe,
             unknown=more['unknownMenus'],newFailures=regression,results=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    data=collect(parser.parse_args().root)
    save(HERE/'guard.json',data)
    print(data['results'],data['unknown'],data['newFailures'])
