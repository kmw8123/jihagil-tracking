"""Public aggregate and source checks only; no access to private sensor rows."""
from . import verify as v
from .check_arrival import report, digest

SOURCE = v.HEIGHT | {'perfloc_track/lift.py', 'perfloc_track/lift_replay.py'}
EXTERNAL = {'perfloc_track/lift.py', 'perfloc_track/lift_eval.py', 'vertical_modes/prepare.py'}


def nist():
    tasks = report('lift_replay', ('tasks',), SOURCE)['tasks']
    v.keys(tasks, v.TASKS)
    for name, task in tasks.items():
        v.keys(task, v.DEVICES)
        for device, row in task.items():
            if name != 'AS5':
                v.equal(row, dict(onsets=0, outside=0), 'Unexpected elevator cue')
                continue
            v.keys(row, ('rides', 'correct', 'missing', 'wrong', 'duplicate', 'onsets', 'outside'))
            v.counts(row, row.keys())
            v.check(row['rides'] == 6 == row['correct']+row['missing'] and
                    row['duplicate'] == row['outside'] == row['wrong'] == 0 and
                    row['onsets'] == row['correct'] == dict(LG=5, Samsung=6,
                    Nexus=6, OnePlus=4)[device], 'Review NIST counts')


def external():
    data = v.read('perfloc_track/lift_validation.json')
    v.keys(data, ('source','participants','records','activities','elevator','other'))
    v.keys(data['source'], EXTERNAL | {'archive','validation','split_manifest'})
    for name in EXTERNAL:
        v.check(digest(name) == data['source'][name], 'Stale validation inputs')
    v.check(data['source']['archive'] ==
            'ace7708f0805638735162ad5b0471d5c3018f2468db79f7995618907510517f3' and
            data['source']['validation'] ==
            '0c28f38db37a1df41d04b45b604cfb5c45dae38841b56f370c248c0fdc25367a' and
            data['source']['split_manifest'] ==
            'e67174cf0891990408743f46a883b2380545fb6fd8659741c416aa92c96425e7',
            'Changed AICOS-HAR source')
    v.check(data['participants'] == 21 and data['records'] == 943, 'Check split')
    labels = {'ElevatorUp': 61, 'ElevatorDown': 64, 'Walking': 249, 'Running': 41,
              'Upstairs': 160, 'Downstairs': 161, 'RampUp': 48, 'RampDown': 46,
              'Sitting': 48, 'Standing': 44, 'LyingDown': 21}
    v.keys(data['activities'], labels)
    groups = dict(elevator=[], other=[])
    for label, row in data['activities'].items():
        v.counts(row, row.keys())
        v.check(row['records'] == labels[label] == row['no_event']+row['with_event'] and
                row['up_reports'] + row['down_reports'] == row['reports'] ==
                row['with_event'] + row['extra_reports'] and
                row['with_event'] == sum(row[k] for k in ('single_up','single_down',
                    'duplicate_up','duplicate_down','mixed')), 'Invalid activity counts')
        if label.startswith('Elevator'):
            side = 'up' if label == 'ElevatorUp' else 'down'
            v.check(row['exact'] == row['single_'+side] and
                    row['correct_reports'] == row[side+'_reports'], 'Incorrect direction grade')
            groups['elevator'].append(row)
        else:
            v.check(row['false_alarm_records'] == row['with_event'] and
                    row['false_reports'] == row['reports'], 'False event accounting')
            groups['other'].append(row)
    for label, rows in groups.items():
        v.equal(v.summed(rows, rows[0].keys()), data[label], 'Activity partition')


def coast():
    expected = SOURCE | {'perfloc_track/coast.py', 'perfloc_track/coast_eval.py',
        'perfloc_track/lift_eval.py', 'perfloc_track/lift_replay.json',
        'perfloc_track/lift_validation.json'}
    data = report('coast', ('tasks','validation'), expected)
    v.keys(data['tasks'], v.TASKS)
    for name, rows in data['tasks'].items():
        v.keys(rows, v.DEVICES)
        for device, row in rows.items():
            v.counts(row, row.keys())
            if name != 'AS5':
                v.equal(row, dict(onsets=0, outside=0), 'Unexpected new NIST report')
                continue
            v.check(row['correct'] == row['onsets'] == dict(LG=5, Samsung=6,
                    Nexus=6, OnePlus=5)[device] and row['rides'] == 6 == row['correct']+row['missing']
                    and row['duplicate'] == row['outside'] == row['wrong'] == 0, 'NIST paired report')
    base = v.read('perfloc_track/lift_validation.json')
    val = data['validation']
    v.keys(val, ('activities','elevator','other'))
    v.keys(val['activities'], base['activities'].keys())
    for name, row in val['activities'].items():
        v.counts(row, row.keys())
        v.check(row['records'] == base['activities'][name]['records'] ==
                row['with_event']+row['no_event'], 'New support')
        v.check(row['with_event'] == sum(row[k] for k in ('single_up', 'single_down',
                'duplicate_up', 'duplicate_down', 'mixed')) and row['reports'] ==
                row['with_event']+row['extra_reports'] == row['up_reports']+row['down_reports'],
                'Report counts')
        if name.startswith('Elevator'):
            side = 'up' if name.endswith('Up') else 'down'
            v.check(row['previous'] == base['activities'][name]['with_event'] and
                    row['with_event'] == row['previous'] + row['gained'] - row['lost'] and
                    row['only_correct'] == row['single_'+side]+row['duplicate_'+side] and
                    row['any_correct'] == row['only_correct']+row['mixed'] and
                    row['exact'] == row['single_'+side], 'Revised detector accounting')
        else:
            v.check(row['false_alarm_records'] == row['with_event'], 'Unexpected false alerts')
    for group in ('elevator','other'):
        rows = [r for k, r in val['activities'].items() if k.startswith('Elevator') == (group == 'elevator')]
        v.equal(v.summed(rows, rows[0].keys()), val[group], 'Coast coverage')


if __name__ == '__main__':
    nist()
    external()
    coast()
    print('Verified both detectors on six simultaneous-device rides and 943 AICOS-HAR validation records.')
