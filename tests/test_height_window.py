"""Offline regression for pressure history, training scope and paired hit accounting."""
import unittest
import numpy as np
from height_window.model import (ARMS, HERE, delayed, design, read, residuals,
                                 sensor, stamp, capture)
from height_window.run import flips, passes


class Dummy:
    def __init__(self, width):
        self.n_features_in_ = width

    def predict(self, x):
        return x[:, 0] + 1.


class HeightWindow(unittest.TestCase):
    def test_latest_vs_delayed(self):
        t = np.arange(31) * .5
        pressure = 1000. * np.exp(-t / 8434.5)
        mats = np.zeros((len(t), 12))
        delayed_x, ok = design(pressure, mats, 4)
        self.assertEqual(ok.tolist(), [False] * 12 + [True] * 19)
        np.testing.assert_allclose(delayed_x[ok, 2], 2.)
        newer = pressure.copy()
        newer[16:] *= 1.04
        a, _ = design(newer, mats, 4)
        np.testing.assert_array_equal(a[:20], delayed_x[:20])
        np.testing.assert_array_equal(delayed(pressure, 4)[4:], pressure[:-4])
        with self.assertRaises(ValueError):
            delayed(pressure, -1)

    def test_prefix_and_missing(self):
        t = np.arange(20) * .5
        a = np.arange(400) * .025
        u = np.column_stack([a, a * 0, np.cos(a), 9.8 + np.sin(a)])
        v = np.column_stack([a, 1000. + .25 * a])
        data = dict(ACCE=u, GYRO=u, PRES=v)
        p, x = sensor(data, t)
        before, imu = sensor({k: q[q[:, 0] <= t[11]] for k, q in data.items()}, t[:12])
        np.testing.assert_array_equal(p[:12], before)
        np.testing.assert_allclose(x[:12], imu)
        p[10] = np.nan
        modes = {(0, 'combined'): Dummy(20), (0, 'pressure'): Dummy(8)}
        out = residuals(p, x, modes, 0)
        for mode in ARMS:
            self.assertTrue(np.all(out[mode][10:19] == 0))
        self.assertNotEqual(out['combined'][-1], 0)
        with self.assertRaises(ValueError):
            sensor(dict(data, PRES=v[::-1]), t)

    def test_scope(self):
        with self.assertRaises(ValueError):
            capture('2019', 'test', 0)
        with self.assertRaises(ValueError):
            capture('2018', 'validation', 15)
        self.assertEqual(flips(np.array([1, 1, 2, 2, 1, np.nan, 2])), (2, 1))
        self.assertEqual(flips(np.array([1, 2] + [2] * 20 + [1])), (2, 0))

    def test_frozen(self):
        f = read(HERE / 'freeze.json')
        r = read(HERE / 'results.json')
        for k, value in f['inputs'].items():
            self.assertEqual(value, stamp(HERE / k), k)
        self.assertEqual(r['freeze'], stamp(HERE / 'freeze.json'))
        self.assertEqual(f['fit']['counts'], dict(walks=311, noPressure=42))
        self.assertEqual([f['fit']['conditions'][s]['windows'] for s in ('0', '4')], [37532, 37262])
        self.assertTrue(r['reusedDevelopment'])
        self.assertFalse(r['testOpened'] or r['fieldVerified'])
        self.assertEqual(r['accepted'], passes(r['nist'], r['ipin']))

    def test_actual_height(self):
        z = read(HERE / 'results.json')['nist']
        self.assertEqual(z['0']['all']['prior']['hit1'], 3018)
        self.assertEqual(z['0']['stairs']['prior']['hit1'], 478)
        self.assertEqual(z['0']['lift']['prior']['hit1'], 46)
        for rows in z.values():
            for name in ARMS:
                line = rows['all'][name]
                self.assertEqual((line['points'], line['missing']), (4148, 1037))
                self.assertEqual(line['hit1'] - rows['all']['prior']['hit1'], line['gained'] - line['lost'])
                for k in ('points', 'hit1', 'hitHalf', 'missing', 'gained', 'lost', 'absoluteMm'):
                    self.assertEqual(sum(rows[g][name][k] for g in ('stairs', 'lift', 'other')), line[k])

    def test_position_controls(self):
        z = read(HERE / 'results.json')['ipin']
        for k, expected in [('research', 663), ('none', 592)]:
            for part in z[k].values():
                self.assertEqual(part['all']['screen']['pass5'], expected)
                for name, line in part['all'].items():
                    self.assertEqual((line['walks'], line['points'], line['ticks']), (63, 691, 56533))
                    self.assertEqual(line['pass5'] + line['wrongXY'] + line['wrongFloor'] + line['missing'], 691)
                    self.assertEqual(line['pass5'] - expected, line['gained'] - line['lost'])
                    self.assertEqual(line['exitRuns'] - line['recoveries'], 63 - line['last'])
                    self.assertEqual(part['missingPressure'][name]['pass5'], part['missingPressure']['screen']['pass5'])
                    if name != 'screen':
                        self.assertEqual(line['pass5'] - part['all']['prior']['pass5'],
                                         line['gainedFromPressure'] - line['lostFromPressure'])

    def test_opposing_or_missing_evidence_cannot_open_floor(self):
        from height_window.support import confirm
        b = np.zeros(12)
        a = np.ones(12)
        d = np.ones(12)
        q = confirm(b, a, d, [0, 1, 2])
        self.assertEqual(q.tolist(), [0, 1, 1, 1, 1] + [0] * 7)
        np.testing.assert_array_equal(confirm(b, a, -d, [0, 1]), b)
        np.testing.assert_array_equal(confirm(b, 2 * a, d, [0, 1, 2]), b)
        broken = b.copy()
        broken[3] = np.nan
        out = confirm(broken, a, d, [0, 1])
        self.assertTrue(np.isnan(out[3]))
        self.assertEqual(out[4], 0)

    def test_expiration_does_not_read_future(self):
        from height_window.expiry import extend, events
        b = np.array([0.] * 7 + [1.] * 5)
        e = np.array([0.] + [1.] * 4 + [0.] * 2 + [1.] * 5)
        z = np.arange(len(b)) * .25
        args = ([0, 1], [0., 3.])
        t = extend(b, e, z, *args)
        np.testing.assert_array_equal(t[:6], extend(b[:6], e[:6], z[:6], *args))
        self.assertEqual(t[5], 1)
        self.assertEqual(events(b, e)['thenConfirmed'], 1)
        self.assertEqual(events(b, t)['confirmed'], 1)
        z[5:] = -1.
        self.assertEqual(extend(b, e, z, *args)[5], 0)

    def test_stable_arms(self):
        q = read(HERE / 'support.json')
        e = read(HERE / 'expiry.json')
        self.assertEqual(q['freeze'], stamp(HERE / 'support-lock.json'))
        self.assertEqual(e['source'], stamp(HERE / 'expiry-lock.json'))
        for path in ('support-lock.json', 'expiry-lock.json'):
            for p, h in read(HERE / path).items():
                self.assertEqual(stamp(HERE / p), h)
        self.assertFalse(q['accepted'] or e['timingPass'])
        self.assertEqual(q['nist']['stairs']['stable']['hit1'], 441)
        self.assertEqual(q['nist']['lift']['stable']['hit1'], 44)
        self.assertEqual(q['nist']['other']['stable']['lost'], 12)
        self.assertEqual(q['nist']['all']['stable']['hit1'], 2965)
        for arm in ('preview', 'extended'):
            r = e['events'][arm]
            self.assertEqual(r['starts'], 74)
            self.assertEqual(r['starts'], r['confirmed'] + r['reverted'])
            self.assertLessEqual(r['thenConfirmed'], r['reverted'])
        for mode, data in e['ipin'].items():
            for name, old in q['ipin'][mode].items():
                self.assertEqual(old, data[name])
            self.assertEqual([data[x]['returns'] for x in ('prior', 'preview', 'extended')], [7, 79, 49])
            self.assertEqual(data['extended']['pass5'], data['prior']['pass5'] + 1)

    def test_arrival_events_are_one_shot_and_can_be_silent(self):
        from height_window.arrival import followup
        from height_window.live import early
        b = np.array([0.] * 8 + [1.] * 3)
        r = dict(base=b, ix=np.arange(8), target=np.ones(8))
        p = np.array([.1] * 4 + [.94] * 4)
        v, starts = early(r, p, .9)
        self.assertEqual(len(starts), 1)
        self.assertEqual(followup(b, v, starts)['leadTicks'], 4)
        z, none = early(r, p, .95)
        self.assertFalse(none)
        np.testing.assert_array_equal(z, b)
        early_row = dict(base=b[:5], ix=np.arange(5), target=np.ones(5))
        u, _ = early(early_row, p[:5], .9)
        np.testing.assert_array_equal(u, v[:5])
        b[6] = np.nan
        z, _ = early(r, p, .9)
        self.assertTrue(np.isnan(z[6]))
        with self.assertRaises(ValueError):
            early(dict(base=b, ix=np.array([2, 2]), target=np.ones(2)), p[:2], .9)
        clean = np.isfinite(b[:8])
        from height_window.arrival import early as frozen
        validated, _ = frozen(dict(base=b, ix=r["ix"][clean], target=r["target"][clean]), p[clean], .9)
        np.testing.assert_array_equal(z, validated)

    def test_arrival_selection_uses_training_only(self):
        from height_window.arrival import eligible
        lock = read(HERE / 'arrival-lock.json')
        q = read(HERE / 'arrival.json')
        for f, h in lock['inputs'].items():
            self.assertEqual(h, stamp(HERE / f))
        self.assertEqual(q['freeze'], stamp(HERE / 'arrival-lock.json'))
        self.assertTrue(q['development'] and q['postHoc'])
        self.assertFalse(q['fieldVerified'])
        meta = lock['fit']
        order = [(v['leadTicks'], float(k)) for k, v in meta['sweep'].items() if eligible(v)]
        self.assertEqual(meta['chosen'], max(order)[1] if order else 1.01)
        self.assertEqual(sum(v['walks'] for v in meta['held'].values()), 269)
        self.assertEqual(sum(v['fit']['frames'] for v in meta['held'].values()), 4 * meta['full']['frames'])
        for group in q['ipin'].values():
            b = group['prior']
            for row in group.values():
                self.assertEqual(row['pass5'] - b['pass5'], row['gained'] - row['lost'])
                self.assertEqual(row['wrongFloor'] + row['wrongXY'] + row['pass5'] + row['missing'], 691)

    def test_stream_adapter_and_pc_recovery(self):
        q = read(HERE / 'live.json')
        self.assertEqual(q['source'], stamp(HERE / 'live.py'))
        self.assertEqual(q['original'], stamp(HERE / 'arrival.json'))
        self.assertEqual(q['callsIncludingPrefixesAndControls']['replayCalls'], 2 * 2 * 51)
        pc = read(HERE / 'pc.json')
        trial = read(HERE / 'recovery.json')
        self.assertTrue(trial['synthetic'])
        self.assertFalse(trial['accepted'] or trial['fieldVerified'] or trial['deployed'])
        self.assertEqual(set(pc['movement']), set(trial['conditions']))
        for condition, v in trial['conditions'].items():
            a, b, z = v['before'], v['after'], v['audit']
            self.assertEqual(a['hit5'], pc['movement'][condition]['current']['hit5'])
            self.assertEqual(b['hit5'] - a['hit5'], z['gains'] - z['losses'])
            self.assertEqual(z['eligibleWindows'], sum(z[k] for k in ('newOnly','oldOnly','both','neither')))
            self.assertEqual(b['n'], b['hit5'] + b['wrongDeck'] + b['far'] + b['missing'])
            self.assertEqual(z['changeBeforeFirst'] + z['changeWhileClosed'] + z['stopChanged'] + z['over750'], 0)
        m = trial['conditions']['joint']['audit']
        self.assertEqual([m[k] for k in ('gains','losses','both','oldOnly','newOnly','neither')], [0,4,2,0,0,29])

    def test_map_corrections_preserve_failures(self):
        q = read(HERE / 'pc.json')
        self.assertTrue(q['synthetic'])
        self.assertFalse(q['deployed'] or q['fieldVerified'] or q['motionPass'])
        self.assertEqual(sum(q['causes'].values()), q['movement']['optical']['old_changeWhileClosed'])
        for m in q['movement'].values():
            self.assertEqual(m['current']['hit5'], m['previous']['hit5'])
            self.assertEqual(sum(m[k] for k in ('new_changeBeforeFirst', 'new_changeWhileClosed',
                             'new_stopChanged', 'new_over750', 'newBetterThanPrevious', 'newWorseThanPrevious')), 0)
        self.assertEqual(q['doksan']['delta'], [2, -243])
        a, z = q['network'], q['recheck']
        self.assertEqual(a['opposed'], a['cause_inside'] + a['cause_knownBM1'] + a['cause_unassigned'])
        self.assertEqual((a['menus'], a['stations'], a['steps']), (1987, 102, 2680139))
        self.assertEqual(z['removed'], a['cause_inside'])
        self.assertEqual(z['unknown'], 2542)
        self.assertEqual(z['added'] + z['changedAtEnds'] + z['insideKept'], 0)
        self.assertEqual(q['pyeongtaekJije']['unresolved'], 2)
