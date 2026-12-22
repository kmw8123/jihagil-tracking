"""Label-free unit checks and an explicit development-only parity entry point.

Run the local 15-walk parity comparison via python -B -m tests.test_blind_upper18.
Ordinary unittest discovery needs no local measurements or model files.
"""
import unittest
from unittest.mock import patch

import numpy as np
from blind_track import upper18 as u


def synthetic(n=84):
    t = .5*np.arange(1, n+1)
    times = np.arange(25*n+1)/50.
    acc = np.column_stack((times, np.zeros((len(times), 2)), np.full(len(times), 9.81)))
    gyro = np.column_stack((times, np.zeros((len(times), 3))))
    mag = np.column_stack((times, times, np.full(len(times), 40.), np.sin(times), -8.+np.cos(times)))
    raw = {}
    for m in u.ARMS:
        level = np.zeros(n)
        active = np.full(n, .5+0j)
        screen = np.column_stack((t, np.zeros(n), level))
        fix = np.full((n, 4), np.nan)
        if m == 'full':
            fix[::4] = np.column_stack((level, t+1., level, level+.7))[::4]
        raw[m] = dict(active=active, screen=screen, fix=fix, goal=t+0j,
                      level=level, take=np.zeros(n, bool))
    return raw, u.sensors(t, acc, mag), acc, gyro, mag


class Fixed:
    def predict(self, x):
        return np.full(len(x), .33)

    def predict_proba(self, x):
        return np.tile([.7, .1, .2], (len(x), 1))


def fake_assets():
    raw, d, *_ = synthetic(32)
    x = raw['none']
    bank = u.signature.profile(x['active'], x['level'], d['mag'], d['valid'])
    bank.update(z=d['t'][::-1]+0j, weight=np.ones(32), mirror=np.zeros(32))
    models = {k: Fixed() for k in ('route', 'session')}
    return dict(survey=bank, local=u.shape.local(bank), power=bank,
                advantage=models, relative=Fixed(), matcher=models,
                field={k+'_power': v for k, v in models.items()},
                pool={k+'_long': v for k, v in models.items()}, value=models)


class UpperReplay(unittest.TestCase):
    def test_future_receipts_and_display_cannot_change_prefix(self):
        with patch.object(u, '_assets', return_value=fake_assets()):
            raw, d, a, g, m = synthetic()
            result = u.run(raw, d, a, g, m)
            k = 61
            for w in raw.values():
                w['screen'][k:, 1] = 5.
                w['active'][k:] = -.4j
            raw['full']['fix'][k:] = np.nan
            m[m[:, 0] > d['t'][k-1], 2:] = 20.
            g[g[:, 0] > d['t'][k-1], 3] = .6
            updated = u.run(raw, u.sensors(d['t'], a, m), a, g, m)
            for key in u.ARMS:
                np.testing.assert_array_equal(result[key][:k], updated[key][:k])
                self.assertTrue(np.isfinite(result[key]).all())
                self.assertFalse(np.array_equal(result[key], updated[key]))

    def test_masked_control_must_reject_radio(self):
        raw, d, *_ = synthetic()
        raw['none']['fix'][3] = [0., 0., 0., .6]
        with self.assertRaisesRegex(ValueError, 'masked'):
            u.controls(raw, d)
        raw['none']['fix'][:] = np.nan
        raw['none']['take'][3] = True
        with self.assertRaisesRegex(ValueError, 'masked'):
            u.controls(raw, d)

    def test_no_radio_crossover_and_no_mutation(self):
        with patch.object(u, '_assets', return_value=fake_assets()):
            raw, d, a, g, m = synthetic()
            screen = raw['full']['screen'].copy()
            result = u.run(raw, d, a, g, m)
            np.testing.assert_array_equal(raw['full']['screen'], screen)
            raw['full']['screen'][:, 0] += 7.
            raw['full']['fix'][:] = np.nan
            changed = u.run(raw, d, a, g, m)
            np.testing.assert_array_equal(result['none'], changed['none'])
            self.assertFalse(np.array_equal(result['full'], changed['full']))

    def test_missing_tick_or_inconsistent_floor_is_rejected(self):
        raw, d, *_ = synthetic()
        d['t'][2] += .01
        with self.assertRaisesRegex(ValueError, 'clock'):
            u.controls(raw, d)
        raw, d, *_ = synthetic()
        orig = dict(v=raw['none']['active'], level=raw['none']['level']+1.)
        with self.assertRaisesRegex(ValueError, 'masked inertial'):
            u.from_prepared(raw, orig, d, {})

    def test_bad_weights_fail_before_deserialization(self):
        u._assets.cache_clear()
        with (patch.object(u.Path, 'read_bytes', return_value=b'bad weights'),
              patch.object(u.joblib, 'load') as load):
            with self.assertRaisesRegex(ValueError, 'training asset'):
                u._assets()
            load.assert_not_called()


def development_parity():
    """Use only sensor columns, frozen timing inputs and existing predicted screens."""
    from aihub71420 import timing
    from stride_field import records
    from wall_field import control

    hashes = timing.read('timing')
    sig = records.manifest()
    files = control.load('control')['files']
    jobs = [job for job in records.pm.jobs() if job[:2] == ('2018', 'validation')]
    if len(jobs) != 15:
        raise ValueError('Expected the 15 development walks')
    ticks = 0
    for job in jobs:
        with np.load(records.source(job), allow_pickle=False) as sensors:
            a, g = sensors['ACCE'], sensors['GYRO']
        with np.load(records.target(job), allow_pickle=False) as aux:
            m = aux['MAGN']
        raw = {mode: timing.load(job, mode, hashes) for mode in u.ARMS}
        previous = records.get(job, sig)
        d = u.sensors(previous['t'], a, m)
        for key, arr in d.items():
            np.testing.assert_array_equal(arr, previous[key])
        result = u.run(raw, d, a, g, m)
        ref = control.inputs(job, files)
        for name in u.ARMS:
            if not np.array_equal(result[name], ref[name]):
                raise ValueError(f'Different {name} screen')
        ticks += len(d['t'])
    print('Exact screen parity:', len(jobs), 'walks,', ticks, 'ticks per arm')


if __name__ == '__main__':
    development_parity()
