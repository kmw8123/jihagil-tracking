"""Numeric projection of local engine replays. Discard all input and trajectory arrays."""
from pathlib import Path
import sys
from .run import read, stamp, save, HERE, require


def counters(row, fields):
    wanted = fields.split()
    require(all(type(row[k]) is int and row[k]>=0 for k in wanted), 'Expected nonnegative counts')
    return {k:row[k] for k in wanted}


def movements(load):
    main = load('particle-trace/joint-window')
    extra = load('particle-trace/other')
    summary = load('particle-trace/summary')
    old = read(HERE/'../height_window/recovery.json')
    modes = {}
    for run in (main,extra):
        require(run['synthetic'] and not run['fieldVerified'], 'PC scope')
        require([run[k] for k in ('stations','menus','traceUsed','finished')]==[102,204,61619,30],
                'Motion coverage')
        for name in run['previous']['all']:
            require(name in old['conditions'] and name not in modes,'Input conditions')
            arm = {}
            for key in ['groups','previous','candidate']:
                d = counters(run[key]['all'][name], 'n hit3 hit5 loss recovered last missing wrongDeck far')
                require(d['hit5']+d['missing']+d['wrongDeck']+d['far']==d['n']==61619,'Motion partition')
                require(d['loss']-d['recovered']==204-d['last'],'Unrecovered')
                arm[key] = d
            require(arm['previous']==old['conditions'][name]['before'],'Different paired replay')
            fields = 'better worse perfect lostPerfect changeBeforeFirst changeWhileClosed over750 stopChanged'
            arm['checks'] = counters(run['audit']['all'][name],fields)
            modes[name] = arm
    require(set(modes)==set(old['conditions']), 'Missing condition')
    trace = main['trace']['budget']
    counts = counters(trace['miss'],'n noPre5 noPost5 resampled5Loss goalHit wrongLevel horizontalMiss')
    stages = counters(trace['covered'],'goalLimited unselected noCompatible goalClosed goalDifferentBank')
    require(counts['n']==counts['noPost5']+sum(stages.values()),'Lost proposal')
    require(counts['goalHit']==stages['goalLimited']+stages['goalClosed']+stages['goalDifferentBank'],
            'Selected goal')
    events = {}
    for kind in ('firstMiss','firstXY'):
        windows = trace['events'][kind]['future']
        s = {k:dict(counters(windows[k],'eligible within5s noWithin5s'),short=windows[k].get('short',0))
             for k in ('hit','withSupport','withoutSupport')}
        for k,v in s['hit'].items():
            require(v==s['withSupport'][k]+s['withoutSupport'][k],'First onset support')
        for v in s.values():
            require(v['eligible']==v['within5s']+v['short']+v['noWithin5s'],'Window partition')
        events[kind] = s
    require(type(summary['accept']) is bool,'Decision')
    return dict(conditions=modes,passed=summary['accept'],failures=counts,supported=stages,events=events,
                transitions=counters(trace['transition'],'motionOrReference wrongLevel resample'))


def landings(load):
    ledger = load('landing-edge/ledger')
    metrics = load('landing-edge/metrics')
    checks = load('landing-edge/checks')
    original = load('landing-edge/replay')
    strict = load('landing-edge/strict-st-0150')
    require(len(original)==len(metrics['strict'])==16 and metrics['independentFieldMeasurements']==0,
            'Landing scope')
    original['st-0150'] = strict
    out = {k:sum(r[k] for r in original.values()) for k in ('steps','gate','arrivals','affected','events')}
    require(out['gate']==out['arrivals']==710,'Menus')
    for key,r in original.items():
        m = r['modes']
        require(m['both']['wrong']==metrics['strict'][key]['remain'],'Version mismatch')
        require(not m['both']['newFlat'] and not m['both']['newWrong'],'New reversal')
    out.update({k:sum(r['modes'][k]['wrong'] for r in original.values())
                for k in ('original','audit','both')})
    out.update(counters(metrics,'source102 afterPrior strictRemaining102 strictUnassignedRemaining'))
    out['reasons'] = counters(ledger['counts'],'terminal surfaceRuleNoRaw largeRise surfaceRule incompleteFace branchOrNoDrop')
    out['cells'] = counters(checks,'stations cells transitions rests oldOverlap exitLinks seoulVeto')
    require(out['audit']==sum(out['reasons'].values()),'Reason coverage')
    require(out['both']==out['strictUnassignedRemaining'] and
            out['afterPrior']-out['strictRemaining102']==out['audit']-out['both'],'Unresolved')
    final = load('landing-edge/final')['totals']
    require(all(out[k]==v for k,v in final.items() if k in out),'Final landing check')
    return out


def starts(load, prefix):
    s = load(prefix+'five')
    z = load(prefix+'all68')
    covered = [row for stat in z['stations'] for row in stat['controls']]
    require(s['engine']==z['engine'] and not z['active'] and not s['active'],'Static engine')
    totals = counters(s['sum'],'prior candidate origins fixedTests ticksPerRun')
    require(len(s['stations'])==5 and totals['origins']*4==totals['fixedTests']==408,'Movement coverage')
    seoul, = [v for v in s['stations'] if v['id']=='st-0150']
    for k in ('prior','candidate'):
        require(totals[k]==sum(r[k]['moving'] for r in s['stations']), 'Movement mismatch')
        totals[k+'Seoul'] = counters(seoul[k], 'moving started blocked')
    for mode in ('normal','elevator'):
        m = [v for v in covered if v['mode']==mode]
        totals[mode] = dict(menus=len(m),changed=sum(bool(v['changed']) for v in m),
                            passed=sum(v['ok'] and v['paid']==1 for v in m))
    items = seoul['markers']
    totals.update(positions=len(items), trials=sum(a['evaluated'] for a in items),
                  short=sum(a['short'] for a in items), returnMm=max(a['maxReverseErrorMM'] for a in items))
    ticks = load(prefix+'ticks')['stations']
    totals['laterSteps'] = [{k: counters(row[k], 'blocked moving') for k in ('old','new')}
                             for row in sorted(ticks,key=lambda item:int(item['exit']))]
    require(sum(v['new']['blocked']-v['old']['blocked'] for v in totals['laterSteps'])==
            totals['candidateSeoul']['blocked']-totals['priorSeoul']['blocked'],'Unexplained regression')
    return totals


def navigation(root, expanded=False):
    base = root/'entry-proof/strict/navigation.json'
    source = base.with_name('navigation40.json') if expanded else base
    q = read(source)
    follow = [z for z in q['tests'] if z['exit'] in ('4','7','8')]
    controls = [z for z in q['tests'] if z['exit'] in ('12','C12')]
    expected = (25,15,40) if expanded else (7,5,12)
    require((len(follow),len(controls),len(q['tests']))==expected,'Replay scope')
    require(len(set(v['id'] for v in q['tests']))==len(q['tests']),'Duplicate menu')
    if expanded:
        require(all(row in q['tests'] for row in read(base)['tests']),'Replay discrepancy')
    require(all(z['before']==z['after'] for z in controls),'Unchanged controls')
    require([q[k] for k in ('sampleCount','blocks','perBlock','metres')]==[128,12,8,.0625],'Scope')
    result = dict(source=stamp(source), synthetic=True, fieldVerified=False, controls=len(controls),
                  changed=len(follow),commands=q['sampleCount'],deployable=False)
    for stage in ('before','after'):
        stats = {k:sum(row[stage][k] for row in follow) for k in ('attempts','held','firstHalf','stuck')}
        stats['liftPeakMm'] = max(row[stage]['peakMm'] for row in q['tests'] if row['mode']=='elevator')
        require(stats['attempts']==len(follow)*q['sampleCount']*q['blocks']*q['perBlock'],'Missing request')
        result[stage] = stats
    return result


def collect(root):
    stamps = {}
    def load(key):
        file = root/(key+'.json')
        stamps[key] = stamp(file)
        return read(file)
    choices = load('entry-proof/candidate-results')['stations'][0]['experiments']
    return dict(synthetic=True, deployed=False, fieldVerified=False, motion=movements(load),
                landings=landings(load), initial=starts(load,'entry-proof/'),
                strict=starts(load,'entry-proof/strict/'),
                disconnected=sum(not e['ok'] for e in choices), fingerprints=stamps)


if __name__=='__main__':
    info = collect(Path(sys.argv[1]))
    save(HERE/'pc.json',info)
    q = navigation(Path(sys.argv[1]))
    save(HERE/'navigation.json',q)
    all_controls = navigation(Path(sys.argv[1]),True)
    save(HERE/'navigation40.json',all_controls)
    print(info['landings']['events'],all_controls)
