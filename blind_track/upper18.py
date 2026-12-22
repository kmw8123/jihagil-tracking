"""Replay the 2018 post-processing chain from two time-aligned sensor displays.

The only lookup tables are frozen training artefacts. All receipts, fields and
motion below come from caller inputs, never from development replay files. The
return values correspond to the screens used as input to sequence matching.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from aihub71420 import advantage, advantage_train
from aihub71420.glide import glide
from correction_value import adaptive, predict as correction, train as value_train
from field_turn import inertial, pattern, predict as power, train as power_train
from motion_consistency import control as ctl, fit, shape
from signal_match.features import magnetic
from stride_field import merge, predict as magnetic_rank, signature, train as stride_train
from track_pool import follow, score, train as pool_train

ARMS = ('full', 'none')
ROOT = Path(__file__).resolve().parents[1]
FILES = dict(advantage=advantage_train.MODEL, field=power_train.MODEL,
             power=power_train.name('2018'), matcher=stride_train.NET,
             survey=stride_train.reference_path('2018'), relative=fit.MODEL,
             pool=pool_train.BUNDLE, value=value_train.MODEL)
WEIGHTS = dict(
    advantage='5f0e6a06df8fe364b6c0aba02f38f48ce73a607f357541a7f88f7bf49023e4a1',
    field='0b720dcd01ea5f60072d08a0846c48fd8e4e70d80808813ef89b62fae6635410',
    power='59d9641eea37cb31bcc6c9c456a0b648bc814c56e52b791ddeffde73b136904f',
    matcher='b73d6fc6201474f5f279328e99c17e1cd79a85d31e4f751296fcd96327a1b184',
    survey='ce2a750e9ecb7fb4e7b00e6122bbae692bf237fe3918ae0281995fc0a564d84f',
    relative='9a8f281a00f696dc52f53ee182473081ebcd17ca5734311de6695b25a3b5455b',
    pool='1a3284b5338fb655127dc1c54efc7b0784d756f1c3c895e2516c1523fac9bfe2',
    value='7c722567512f7465323a163929aa509d0ccff5d28420588c1fb046dfe0b462d9')


def stamp():
    names = (
        'blind_track/upper18.py', 'signal_match/features.py', 'tracking/motion.py',
        'aihub71420/advantage.py', 'aihub71420/glide.py', 'stride_field/signature.py',
        'stride_field/predict.py', 'stride_field/merge.py', 'motion_consistency/control.py',
        'motion_consistency/shape.py', 'field_timing/audit.py', 'field_timing/evidence.py',
        'field_timing/rejoin.py', 'field_timing/steer.py', 'track_pool/score.py',
        'track_pool/pool.py', 'track_pool/follow.py', 'field_turn/inertial.py',
        'field_turn/pattern.py', 'field_turn/predict.py', 'field_turn/radio.py',
        'correction_value/features.py', 'correction_value/predict.py',
        'correction_value/sources.py', 'correction_value/controller.py',
        'correction_value/adaptive.py')
    return dict(source={name: sha256((ROOT/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                        for name in names}, weights=WEIGHTS.copy())


@lru_cache(maxsize=1)
def _assets():
    result = {}
    for name, path in FILES.items():
        data = path.read_bytes()
        if sha256(data).hexdigest() != WEIGHTS[name]:
            raise ValueError(f'Unrecognised 2018 training asset: {name}')
        if name in ('survey', 'power'):
            with np.load(BytesIO(data), allow_pickle=False) as f:
                result[name] = dict(f)
        else:
            result[name] = joblib.load(BytesIO(data))
    result['local'] = shape.local(result['survey'])
    return result


def sensors(t, acc, mag):
    """Gravity-aligned magnetic inputs for the original and relative matchers."""
    x, valid = magnetic(t, acc, mag)
    return dict(t=t, mag=x[:, :3].astype('f4'), valid=valid)


def _check(data, d):
    t = d['t']
    n = len(t)
    if (not n or t.shape != (n,) or not np.isfinite(t).all() or
            not np.allclose(np.diff(t), .5, rtol=0, atol=1.e-6)):
        raise ValueError('Expected a nonempty half-second clock')
    for m in ARMS:
        w = data[m]
        if (w['screen'].shape != (n, 3) or w['fix'].shape != (n, 4) or
                any(w[k].shape != (n,) for k in ('active', 'take', 'level')) or
                not np.isfinite(w['active']).all() or w['take'].dtype != bool):
            raise ValueError('Inconsistent display inputs')
    masked = data['none']
    if masked['take'].any() or np.isfinite(masked['fix'][:, 3]).any():
        raise ValueError('Radio received by masked branch')


def controls(raw, d):
    """Rebuild original magnetic matches and both zone displays from timing inputs."""
    _check(raw, d)
    models = _assets()
    v, level = raw['none']['active'], raw['none']['level']
    profile = signature.profile(v, level, d['mag'], d['valid'])
    original = magnetic_rank.estimate(profile, models['survey'], models['matcher'])
    original.update(v=v, level=level)
    align = merge.align(original, 'route')
    views = {}
    for mode in ARMS:
        w = {k: raw[mode][k] for k in ('screen', 'active', 'level', 'take', 'goal', 'fix')}
        if mode == 'full':
            w['screen'] = glide(w, *advantage.decide(w, list(models['advantage'].values())))
        w['route'] = merge.display(w, align)
        screen = ctl.zone(w, original)
        views[mode] = dict(screen=screen, active=w['active'], level=w['level'],
                           take=w['take'], fix=w['fix'])
    return views, original


def _pool(w, a, b, models, policy):
    data = score.initialize(w, a, b)
    pred = score.score(data, ctl.pos(w['screen'])[:, None], models)
    return follow.render(w, score.select(pred, 0), policy)[0]


def from_prepared(controls, original, d, obs):
    """Motion-consistency inputs and field_turn.inertial.sense output to screens."""
    _check(controls, d)
    v, level = original['v'], original['level']
    if (not np.array_equal(v, controls['none']['active']) or
            not np.array_equal(level, controls['none']['level'], equal_nan=True)):
        raise ValueError('Magnetic retrieval requires the masked inertial branch')
    models = _assets()
    profile = signature.profile(v, level, d['mag'], d['valid'])
    relative = shape.match(shape.local(profile), models['local'], models['relative'])
    relative.update(v=v, level=level)
    # Only the power branch enters the persistent controller. The alternative
    # "turn" display was evaluated separately and is not part of this model.
    inputs = pattern.spatial(v, level, obs)
    candidates = power.estimate(inputs, models['power'], models['field'], 'power')
    screens = {}
    for mode in ARMS:
        w = controls[mode]
        base = _pool(w, original, relative, models['pool'], 'single')
        alternate = _pool(w, candidates, relative, models['pool'], 'pool')
        ref = dict(baseline=base, power_pool=alternate)
        active = dict(w, screen=base)
        data = correction.prepare(active, original, relative)
        p = correction.score(data, models['value'])
        screens[mode] = adaptive.replay(active, p, ref)[0]['persistent']
    return screens


def replay(controls, original, d, acc, gyro, mag):
    return from_prepared(controls, original, d, inertial.sense(d['t'], acc, gyro, mag))


def run(raw, d, acc, gyro, mag):
    """Return full/none Nx3 screens. raw holds both AI Hub timing dictionaries.

    Input d must contain t, mag and valid from sensors(). ACCE/GYRO have
    receipt time and three axes, MAGN has receipt time, device time and axes.
    """
    with threadpool_limits(limits=1):
        views, original = controls(raw, d)
        return replay(views, original, d, acc, gyro, mag)
