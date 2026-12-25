"""Replay the long recordings omitted by the first duration guard, unchanged clock."""
import io
import json
import sys
import base64
from pathlib import Path
from subprocess import Popen, PIPE
from collections import Counter
import numpy as np
from carry_pressure import experiment as cohort, export as fmt

HERE = Path(__file__).parent


def replay(path):
    X, y, who, activities = cohort.rows('validation', cohort.assignment())
    with np.load(io.BytesIO(cohort.original('validation')), allow_pickle=False) as data:
        np.testing.assert_array_equal(data['subject'], who)
        trials = data['activity']
    counts = Counter()
    with Popen(['node', str(HERE/'activity.mjs'), path, '--long'],
               stdin=PIPE, stdout=PIPE, text=True, encoding='ascii') as proc:
        def call(**packet):
            arrays = [np.frombuffer(base64.b64decode(packet[k]), '<f8').reshape(-1, n)
                      for k, n in [('a',4), ('g',4), ('p',2)] if packet[k]]
            if not arrays:
                return [None]
            first, last = min(a[0,0] for a in arrays), max(a[-1,0] for a in arrays)
            if first < 0 or last-first < 1800:
                return [None]
            print("Extended replay", int(last-first), flush=True)
            proc.stdin.write(json.dumps(packet)+'\n')
            proc.stdin.flush()
            return [json.loads(proc.stdout.readline())]
        rows, archive = fmt.sensors(who, trials, call)
        proc.stdin.close()
        assert proc.wait(timeout=30)==0
    assert len(rows)==len(y)==943
    for label, row in zip(y,rows,strict=True):
        if row is None:
            continue
        # Restrict the additive correction to originally omitted negatives.
        assert int(label) in (0,1,2) and 'issue' not in row
        counts['total'] += 1
        if row['usable']:
            counts['with_pressure'] += 1
        for method in ('seen','unfiltered'):
            if row[method]:
                counts[method+'_with_pressure' if row['usable'] else method+'_insufficient_pressure'] += 1
                counts[method] += 1
    return dict(archive=archive,counts=dict(counts))


def combine(first,extra):
    base=json.loads(json.dumps(first))
    c=Counter(extra['counts'])
    assert base['archive']==extra['archive']
    assert base['clock_issues'].pop('time_span')==c['total'] and not base['clock_issues']
    for m in ('seen','unfiltered'):
        parts=base[m]
        parts['with_pressure']['other']+=c['with_pressure']
        parts['insufficient_pressure']['other']-=c['with_pressure']
        for name in ('with_pressure','insufficient_pressure'):
            parts[name]['false_alarm']+=c[m+'_'+name]
        parts['all']['false_alarm']+=c[m]
    base['replayed_long']=c['total']
    return base


if __name__=='__main__':
    def verify(key, value):
        path=HERE/(key+'.json')
        if '--write' in sys.argv:
            with path.open('x', encoding='utf8', newline='\n') as f:
                f.write(json.dumps(value,indent=2)+'\n')
        else:
            assert value==json.loads(path.read_text('utf8'))
        print(value,flush=True)
    if '--merge-only' not in sys.argv:
        verify('long',replay(sys.argv[1]))
    if (HERE/'activity.json').is_file():
        verify('full',combine(*(json.loads((HERE/(k+'.json')).read_text('utf8'))
                                for k in ('activity','long'))))
