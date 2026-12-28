"""Post-result unit and matched-support audit. Does not change PLAN.md."""
import argparse
from dataclasses import replace
import json
from math import isfinite
import numpy as np
from . import study as s

OUTPUT = s.HERE / 'audit.json'


def directed_drop(sign, p0, p1):
    return sign * float(p0-p1) if isfinite(p0) and isfinite(p1) else None


def pressure_pairs(rows, signals):
    pressure_rows = []
    for row in rows:
        ms, bins = signals[row.phone]
        v = row.visit
        a, b = s.grade.lookup(bins, ms[[v.start,v.end]], ms[-1])
        drop = directed_drop(v.sign, a, b)
        s.require((drop is None) == (row.reads[0][0] is None), 'Sample coverage changed')
        pressure_rows.append(replace(row, reads={0: (drop,None)}))
    pairs = s.c.pairs(pressure_rows, s.grade.errors)
    for q in pairs.values():
        q['abs_diff_hPa'] = q.pop('abs_diff_m')
    return pairs


def evaluate():
    main = json.loads(s.OUTPUT.read_text('utf8'))
    pin = s.stamp()
    prior = json.loads(s.grade.OUTPUT.read_text('utf8'))
    s.require(main['source_sha256_lf'] == pin and s.grade.stamp() == prior['source_sha256_lf']
              and s.base.reference.SPEC[1] == main['archive_sha256'], 'Source changed')
    with s.base.reference.archive(offline=True) as z:
        xyz = s.grade.read_survey(z)
        visits, geometry = s.boundary_table(xyz)
        signals = s.devices(z, xyz, prior)
    rows = s.c.replay(visits, list(signals), lambda v,p,t: s.measure(signals,v,p,t))
    reproduced = s.c.evaluate(rows, signals, s.grade.errors)
    s.require(geometry == main['geometry'] and all(main[k]==v for k,v in reproduced.items()),
              'Primary analysis did not reproduce')
    pairs = pressure_pairs(rows,signals)
    s.require(all(q['observed']==main['pair_diff'][k]['observed'] for k,q in pairs.items()),
              'Pair coverage changed')
    shared = [r for r in rows if r.prior['strict'] is not None and
              r.prior['other_edge'] is not None and r.reads[0][0] is not None]
    controls = {k:s.c.score(shared,s.grade.errors,k) for k in ('strict','other_edge')}
    s.require(controls['strict']['survey']==controls['other_edge']['survey'],'Support mismatch')
    s.require(pin == s.stamp(), 'Source changed')
    return dict(post_result=True, independent_test=False, reproduced=True,
                source_sha256_lf={k:s.base.digest(s.HERE/k) for k in ('audit.py','summary.json')},
                pair_diff=pairs, common_support=controls)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--save',action='store_true')
    args = cli.parse_args()
    result = evaluate()
    s.require(not OUTPUT.is_symlink(),'Unexpected path')
    if args.save and not OUTPUT.exists():
        with OUTPUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        s.require(result==json.loads(OUTPUT.read_text('utf8')), 'Different audit')
    print('Verified AS4 primary aggregates, pressure units and support')
