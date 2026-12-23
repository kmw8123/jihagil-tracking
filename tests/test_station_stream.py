"""Synthetic station adapter and aggregate checks only. No sensor logs or map files."""
import json
import unittest

import numpy as np

from station_stream import StationStream
from station_stream import check
from stationmap import Station
from stationmap.projection import Projection
from tracking.evaluate import evaluate
from tracking.train import xy


def fake_station():
    # A synthetic offset, angle and radius independent of the actual app placement.
    projection = Projection('gangnam', 200000., 600000., .47, 100.)
    geo = dict(origin=projection.wgs84([0., 0.]), levels=np.arange(-4, 1))
    return Station(geo, projection, {}, 0)


def restore(adapter, frames):
    result = np.full((len(frames), 3), np.nan)
    for i, frame in enumerate(frames):
        if frame['valid']:
            result[i, :2] = adapter.model_xy([frame['x'], frame['z']])
            result[i, 2] = 0 if frame['floor'] == 'G' else -int(frame['floor'][1:])
    return result


class StationDisplayTests(unittest.TestCase):
    def setUp(self):
        self.station = fake_station()
        self.adapter = StationStream(self.station)

    def test_direct_and_inverse_match_model_coordinates(self):
        xz = np.array([[0., 0.], [17.4, 9.2], [-7., -20.], [30., -8.]])
        ll = self.station.projection.wgs84(xz)
        en = xy(np.c_[np.zeros(4), ll, np.zeros(4)], self.station.geo['origin'])
        np.testing.assert_allclose(self.adapter.model_xy(xz), en, rtol=0., atol=1.e-7)
        np.testing.assert_allclose(self.adapter.original_xz(en), xz, rtol=0., atol=1.e-5)
        np.testing.assert_allclose(self.adapter.original_xz(en[2]), xz[2], rtol=0., atol=1.e-5)

    def test_first_fix_is_not_rebased_and_no_route_affects_later_points(self):
        first = self.adapter.tick(7., [20., 19., -2])
        second = self.adapter.tick(7.5, [-40., -9., -3])
        standalone = StationStream(self.station).tick(7.5, [-40., -9., -3])
        self.assertEqual(second, standalone)
        self.assertEqual(set(first), {'t_s', 'valid', 'x', 'z', 'floor'})
        np.testing.assert_allclose(restore(self.adapter, [first, second]),
                                   [[20., 19., -2], [-40., -9., -3]], rtol=0., atol=1.e-5)

    def test_equal_horizontal_fix_can_be_on_different_floors(self):
        frames = [self.adapter.tick(i*.5, [9.75, -16.8, -i]) for i in range(5)]
        self.assertEqual([r['floor'] for r in frames], ['G', 'B1', 'B2', 'B3', 'B4'])
        self.assertEqual(len({(r['x'], r['z']) for r in frames}), 1)
        self.assertTrue(all(r['valid'] and 'y' not in r for r in frames))

    def test_no_stale_fix_or_unregistered_floor_on_invalid_tick(self):
        self.adapter.tick(0., [7., 12., 0])
        bad = [(None, False), ([7., 12., -2], False), ([7., 12., np.nan], True),
               ([7., 12., -5], True), ([7., 12., -1.4], True),
               ([np.inf, 0., 0], True), ([120., 0., -3], True), ([1.e300, 0., -3], True)]
        for i, (model, valid) in enumerate(bad, start=1):
            row = self.adapter.tick(i*.5, model, valid)
            self.assertEqual(row, dict(t_s=i*.5, valid=False, x=None, z=None, floor=None))
            json.dumps(row, allow_nan=False)
        good = self.adapter.tick((len(bad)+1)*.5, [0., 0., -1], np.bool_(True))
        self.assertTrue(good['valid'])
        self.assertEqual(good['floor'], 'B1')

    def test_bad_clock_or_wrong_shape_does_not_advance(self):
        for t in (-1., True, np.nan, np.inf, '0'):
            with self.assertRaises(ValueError):
                self.adapter.tick(t, [0., 0., 0.])
        self.adapter.tick(.2, None, False)
        for t in (.2, .1, 1.2, .7001, 500.2):
            with self.assertRaises(ValueError):
                self.adapter.tick(t, None, False)
        for x in (None, [0., 0.], [[1., 2., 0]], ['1', '2', '0'], [1.j, 2., 0.]):
            with self.assertRaises(ValueError):
                self.adapter.tick(.7, x)
        with self.assertRaises(ValueError):
            self.adapter.tick(.7, [1., 2., 0], valid=1)
        self.assertTrue(self.adapter.tick(.7, [1., 2., 0])['valid'])

    def test_reject_mismatched_origin_levels_or_site(self):
        for key, value in [('origin', self.station.geo['origin'] + .0001),
                           ('levels', [0., 0.]), ('levels', [-1.5, 0.])]:
            other = fake_station()
            other.geo[key] = np.asarray(value)
            with self.assertRaises(ValueError):
                StationStream(other)
        foreign = Projection('ddp', 200000., 600000., .47, 100.)
        with self.assertRaises(ValueError):
            StationStream(Station(self.station.geo, foreign, {}, 0))

    def test_synthetic_controller_output_and_future_changes(self):
        from radius_trail.follow import Follower
        from radius_trail.steady import Steady

        def replay(v):
            follower, stable = Follower(), Steady()
            stream = StationStream(self.station)
            model, frames = [], []
            base = 8.+3.j
            for i, step in enumerate(v):
                f = -1 if i < 13 else -2
                base += step
                candidate = base+(.5j if i == 6 else 0j)
                p = follower.update(base, f, step, candidate)
                shown = stable.tick(p, f, step)
                row = [shown.real, shown.imag, f]
                model.append(row if i != 9 else [np.nan]*3)
                frames.append(stream.tick(2.5+i*.5, row, valid=i != 9))
            return np.asarray(model), frames

        v = np.tile([.5, .5j, -.5, -.5j], 6)
        model, frames = replay(v)
        self.assertEqual(frames[:14], replay(np.r_[v[:14], -v[14:]])[1][:14])
        np.testing.assert_allclose(restore(self.adapter, frames), model,
                                   rtol=0., atol=1.e-5, equal_nan=True)
        json.dumps(frames, allow_nan=False)

    def test_scoring_after_roundtrip_keeps_missing_and_wrong_floor(self):
        times = np.arange(1, 6)*.5
        edits = [[0., 0., 0.], [4., 0., 0.], [6., 0., 0.], [0., 0., -1.], [np.nan]*3]
        frames = [self.adapter.tick(t, row) for t, row in zip(times, edits, strict=True)]
        origin = self.station.geo['origin']
        labels = np.column_stack((np.r_[0., times], np.tile(origin, (6, 1)), np.zeros(6)))
        expected = evaluate(times, np.asarray(edits), labels, origin)
        actual = evaluate(times, restore(self.adapter, frames), labels, origin)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-5)
        self.assertEqual(int(((actual[:, 0] <= 5.) & (actual[:, 1] == 1.)).sum()), 2)
        self.assertFalse(np.isfinite(actual[-1, 0]))


class AggregateTests(unittest.TestCase):
    def test_local_code_and_anonymous_totals(self):
        record = json.loads((check.HERE/'report.json').read_text(encoding='utf8'))
        self.assertEqual(record['source']['adapter'], check.hashes(check.HERE, check.SOURCE))
        self.assertEqual(set(record['source']['app']), set(check.APP_CODE + check.MAP))
        self.assertEqual(record['station'], 'gangnam')
        n = record['explicit_floor_samples']
        self.assertEqual(n, sum(v['total'] for v in record['floors'].values()))
        self.assertEqual(set(record['floors']), {'G', 'B1', 'B2', 'B3', 'B4'})
        for item in record['floors'].values():
            self.assertEqual(sum(item['counts'].values()), item['total'])
            self.assertEqual(item['converted'], item['total'])
            self.assertTrue(0 < item['distinct_xz'] <= item['total'])
            for key in ('max_xz_error_m', 'max_en_error_m'):
                self.assertTrue(0 <= item[key] < 1.e-5)
        self.assertGreater(record['distinct_xz_multiple_levels'], 0)
        self.assertEqual(record['native']['samples'], n + record['connector_interiors_xz_only'])
        self.assertTrue(0 <= record['native']['max_xz_error_m'] < 1.e-5)
        self.assertTrue(0 <= record['max_fixture_error_m'] < .008)
        for key in ('max_interior_xz_error_m', 'max_support_en_error_m'):
            self.assertTrue(0 <= record[key] < 1.e-5)


if __name__ == '__main__':
    unittest.main()
