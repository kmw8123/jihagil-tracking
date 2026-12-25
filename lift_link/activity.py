"""Run exactly the original AICOS development partition. Keep sensor windows local."""
from pathlib import Path
from subprocess import Popen, PIPE
from collections import Counter
import sys
import io
import json
import numpy as np
from carry_pressure import export as fmt
from carry_pressure import experiment as cohort


def run(path):
    groups = cohort.assignment()
    x, y, person, acts = cohort.rows('validation', groups)
    with np.load(io.BytesIO(cohort.original('validation')), allow_pickle=False) as data:
        np.testing.assert_array_equal(person, data['subject'])
        trials = data['activity']
    assert len(x) == len(y) == 943 and len(set(person)) == 21
    with Popen(['node', str(Path(__file__).with_suffix('.mjs')), str(path)],
               stdin=PIPE, stdout=PIPE, text=True, encoding='ascii') as proc:
        def call(**blob):
            proc.stdin.write(json.dumps(blob)+'\n')
            proc.stdin.flush()
            return [json.loads(proc.stdout.readline())]
        records, archive = fmt.sensors(person, trials, call)
        proc.stdin.close()
        assert proc.wait(timeout=15) == 0
    out = {'records': len(records), 'subjects': len(set(person)), 'archive': archive,
           'split': 'validation', 'use_for_station_accuracy': False,
           'clock_issues': dict(Counter(q['issue'] for q in records if 'issue' in q))}
    for method in ('unfiltered', 'seen'):
        counts = {'all': Counter(), 'with_pressure': Counter(), 'insufficient_pressure': Counter()}
        for label, r in zip(y, records, strict=True):
            target = {3: 1, 4: -1}.get(int(label))
            for q in [counts['all'], counts['with_pressure' if r['usable'] else 'insufficient_pressure']]:
                if target:
                    q['elevator'] += 1
                    q['correct_direction_only'] += int(r[method] == [target])
                    q['opposite_at_least_once'] += int(-target in r[method])
                    q['omitted'] += int(not r[method])
                else:
                    q['other'] += 1
                    q['false_alarm'] += int(bool(r[method]))
        out[method] = counts
    return out


if __name__ == '__main__':
    result = run(sys.argv[1])
    path = Path(__file__).with_suffix('.json')
    if '--write' in sys.argv:
        with path.open('x', encoding='utf8', newline='\n') as file:
            file.write(json.dumps(result, indent=2)+'\n')
    else:
        assert json.loads(path.read_text('utf8')) == result
    print(result)
