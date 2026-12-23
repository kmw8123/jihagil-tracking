"""Check the single-scan path against existing day-split inference on local AI Hub ZIPs."""
import numpy as np
from threadpoolctl import threadpool_limits

from aihub71420.station_check import raw_rows
from uah_trial.verify import check
from . import HERE, SITES, assess, fit, hashes, network, read, save
from .snapshot import SnapshotLocator


def source():
    return hashes('snapshot.py raw_check.py ../aihub71420/station_check.py '
                  '../aihub71420/importer.py gangnam-comparison.json ddp-comparison.json')


def inspect(site):
    loc = SnapshotLocator.load(site)
    d, s, tr, _, te, slots, split = fit.data(site, 'day')
    frozen = read(site+'-day')['split']
    check(all(frozen[k] == v for k, v in split.items()), 'Changed partition')
    check(np.array_equal(loc._net['slots'], slots), 'Different transmitters')
    _, live = fit.design(s, tr, slots)
    pts = np.unique(d['points'][d['pid'][tr[live]]], axis=0)
    check(np.array_equal(pts, loc._net['points']), 'Changed station lattice')
    # Unambiguous TL/VL ordinal only. This does not alter the accuracy denominator.
    count = np.bincount(d['pid'])
    pool = te[count[d['pid'][te]] == 225]
    check(len(pool) >= 128, 'Insufficient complete rows')
    ids = pool[np.linspace(0, len(pool)-1, 128, dtype=int)]
    x, ok = fit.design(s, ids, slots)
    batch = network.predict(loc._net, x, ok)
    top, high = assess.support(loc._net, x, ok)
    missing = checked = 0
    drift = gap = 0.
    for k, (radio, mag, _) in enumerate(raw_rows(site, d, ids)):
        check(np.array_equal(loc.features(radio, mag)[0], x[k]), 'Raw features differ')
        pos = loc.locate(radio, mag)
        if pos is None:
            check(not ok[k] and np.isnan(batch[k]).all(), 'Lost valid fix')
            missing += 1
            continue
        check(ok[k] and pos['floor'] is None and pos['zone_index'] == batch[k, 0],
              'Incorrect region or unsupported floor')
        ranks = pos['candidates']
        check(len(ranks) == 3 and [r['zone_index'] for r in ranks] == top[k].tolist(),
              'Candidate order changed')
        err = float(np.linalg.norm(np.asarray(pos['grid_xy'])-batch[k, 1:]))
        diff = abs(float(high[k])-ranks[0]['mass'])
        check(err <= 1.e-4 and diff <= 1.e-5, 'Single-scan disagreement')
        drift, gap = max(drift, err), max(gap, diff)
        checked += 1
    check(checked+missing == len(ids) and checked >= 96, 'Incomplete replay')
    return dict(replayed=len(ids), resolved=checked, missing=missing, top3_agree=checked,
                max_error_grid=drift, max_leader_delta=gap)


def main():
    initial = source()
    result = dict(source=initial, stations={site:inspect(site) for site in SITES})
    check(initial == source(), 'Changed replay sources')
    if (HERE/'raw.json').exists():
        old = read('raw')
        check(old['source'] == initial, 'Different replay code')
        for site, row in result['stations'].items():
            for k in ('replayed', 'resolved', 'missing', 'top3_agree'):
                check(row[k] == old['stations'][site][k], 'Different replay counts')
    else:
        save(HERE/'raw.json', result)
    print(result['stations'])


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
