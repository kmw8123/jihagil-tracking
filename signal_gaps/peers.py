"""Summarize other validation walks sharing the same marker sequence, never coordinates."""
import json
from .measure import source, target, jobs
from .summarize import HERE
import numpy as np


def same_path(rows, index):
    a = rows[index]
    others = [r for i, r in enumerate(rows) if i != index and r['yr'] == a['yr']
              and r['route'] in (a['route'], a['route'][::-1])]
    result = dict()
    for name, subset in [('either_direction', others),
                         ('same_direction', [r for r in others if r['route'] == a['route']]),
                         ('same_pressure', [r for r in others if r['pres'] == a['pres']])]:
        keys = ['references', 'pass5', 'floor_count', 'wrong_xy_only']
        result[name] = dict(records=len(subset), records_with_mag=sum(r['mag'] for r in subset),
                            **{k:sum(r['scores'][k] for r in subset) for k in keys})
    return result


def report():
    data = json.loads((HERE/'evidence.json').read_text('utf8'))['records']
    rows = []
    for job in jobs():
        yr, part, i = job
        if part != 'validation':
            raise ValueError('Validation only')
        name = f'{yr}-{i:03}'
        with np.load(source(job), allow_pickle=False) as f:
            route = tuple(map(tuple, np.round(f['POSI'][:, 1:4], 7)))
            pres = bool(len(f['PRES']))
        with np.load(target(job), allow_pickle=False) as f:
            mag = bool(len(f['MAGN']))
        rows.append(dict(yr=yr, name=name, scores=data[name], route=route, pres=pres, mag=mag))
    return dict(records=len(rows), no_pressure=sum(not a['pres'] for a in rows),
                without_magnetic={a['name']:dict(pressure=a['pres'], peers=same_path(rows, i))
                                  for i, a in enumerate(rows) if not a['mag']})


if __name__ == '__main__':
    result = report()
    f = HERE/'peers.json'
    if f.exists():
        if json.loads(f.read_text('utf8')) != result:
            raise RuntimeError('Unexpected peer summary')
    else:
        f.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8', newline='\n')
    print(result)
