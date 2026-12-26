"""Numeric-only projection of the independent PC recovery check."""
from pathlib import Path
import sys
from .model import HERE, read, require, save, stamp

METRICS = ('n', 'missing', 'hit3', 'hit5', 'wrongDeck', 'far', 'loss', 'recovered', 'last')
CHECKS = ('menus', 'n', 'better', 'worse', 'lostPerfect', 'gains', 'losses', 'deckGains',
          'deckLosses', 'recoveryMenus', 'recoveryChanged', 'changeBeforeFirst',
          'changeWhileClosed', 'over750', 'stopChanged', 'budget_blocked', 'candidate_blocked',
          'budget_longStarts', 'candidate_longStarts', 'budget_longTicks', 'candidate_longTicks',
          'oldOnly', 'newOnly', 'both', 'neither', 'eligibleWindows', 'truncated')


def subset(row, keys):
    require(all(type(row[k]) is int and row[k] >= 0 for k in keys), 'Invalid count')
    return {k: row[k] for k in keys}


def summarize(folder):
    trial = folder / 'particle-recovery'
    previous = read(HERE / 'pc.json')['movement']
    batch = read(trial / 'result.json')
    first = read(trial / 'first.json')
    require(batch['synthetic'] and not batch['fieldVerified'], 'PC only')
    require([batch[k] for k in ('stations','menus','traceUsed')] == [102, 204, 61619], 'Coverage')
    require(batch['frozen'] == read(trial / 'frozen.json'), 'Different lock')
    groups = {}
    for condition, original in previous.items():
        before = subset(batch['previous']['all'][condition], METRICS)
        now = subset(batch['candidate']['all'][condition], METRICS)
        audit = subset(batch['audit']['all'][condition], CHECKS)
        require(before == subset(original['current'], METRICS), 'Different prior')
        require(now['hit5'] - before['hit5'] == audit['gains'] - audit['losses'], 'Pairing')
        require(audit['eligibleWindows'] == sum(audit[k] for k in ('oldOnly','newOnly','both','neither')),
                'Unmatched recovery event')
        require(now['n'] == sum(now[k] for k in ('hit5','far','wrongDeck','missing')), 'Denominator')
        require(now['loss'] - now['recovered'] == audit['menus'] - now['last'], 'Final state')
        groups[condition] = dict(before=before, after=now, audit=audit)
    require(first['audit']['joint'] in batch['stationsDetail'].values(), 'First replay mismatch')
    require(type(batch['accept']) is bool, 'Verdict')
    return dict(synthetic=True, fieldVerified=False, deployed=False, accepted=batch['accept'],
                fingerprints={k: stamp(trial / k) for k in ('first.json', 'frozen.json', 'result.json')},
                doksan=subset(first['audit']['joint'], CHECKS), conditions=groups)


if __name__ == '__main__':
    report = summarize(Path(sys.argv[1]))
    save('recovery.json', report)
    print(report['conditions']['joint'], report['accepted'])
