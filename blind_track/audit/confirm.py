"""Private post-score verification using NumPy, without any tracking imports."""
import json
import numpy as np
from .. import guard, layout


def check(ok):
    if not ok:
        raise ValueError('Mismatch during independent post-score check')


def main():
    reported = json.loads((guard.HERE/'scores.json').read_text('utf8'))
    root = guard.verify()
    check(guard.fingerprint(root/'sealed.json') == reported['sealed_sha256'])
    sealed = json.loads((root/'sealed.json').read_text('utf8'))
    check(set(sealed['forecasts']) == layout.CASES)
    for year, release in layout.PACKAGES.items():
        sums = {(k, v): np.zeros(6, dtype=int) for k in layout.ARMS[year] for v in ('before', 'after')}
        count = points = 0
        with release.archive() as z:
            for i, _, gt in layout.files(year, z):
                rows = np.loadtxt(z.open(gt), delimiter=',', ndmin=2)
                if year == '2018':
                    rows[:, 0] = (rows[:, 0] - 1515688724000.) * .001
                    rows[:, [1,2]] = rows[:, [2,1]]
                else:
                    check(len(np.unique(rows[:, 4])) == 1)
                count += 1
                points += len(rows)
                for k in layout.ARMS[year]:
                    name = f'{year}-{i:02d}-{k}'
                    path = root/(name+'.npz')
                    check(guard.fingerprint(path) == sealed['forecasts'][name]['sha256'])
                    with np.load(path, allow_pickle=False) as a:
                        np.testing.assert_allclose(a['start'], rows[0,:4], rtol=0, atol=1.e-8)
                        lat, lon = a['origin']
                        t = a['t']
                        paths = dict(before=a['base'],after=a['view'])
                    for marker in rows[1:]:
                        stamp, north, east, level = marker[:4]
                        eligible = np.where((t <= stamp) & (t >= stamp-.501))[0]
                        for key, xyf in paths.items():
                            total = sums[k,key]
                            total[0] += 1
                            if not len(eligible) or not np.isfinite(xyf[eligible[-1]]).all():
                                total[1] += 1
                                continue
                            x,y,f = xyf[eligible[-1]]
                            dx = x - (east-lon)*111320*np.cos(np.radians(lat))
                            dy = y - (north-lat)*111320
                            err = np.hypot(dx,dy)
                            total[2:] += [level == f, err <= 5, (level == f and err <= 5),
                                          (level == f and err <= 3)]
        for (k,v), totals in sums.items():
            r = reported['results'][k]['scores'][v]
            check(totals.tolist() == [r[n] for n in ('references', 'missing', 'floor_count',
                                                          'xy_count','pass5','pass3')])
        print(year, 'verified', count, 'launches,', points-count, 'scored checkpoints')


if __name__ == '__main__':
    main()
