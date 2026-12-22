"""Prepare private, sensor-only evidence, with exactly the previous control."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import sys

import cv2
import numpy as np
from field16 import prepare, stress
from field16.prepare import sv, cache
from uah_trial import plan, landings, tracker, sensitivity
from tracking.train import xy
from match_guard import guard, predict
from trail_vote import observations, replay, handoff, vote, policy
from outage import guard as blackout
from . import MODES, stamps

LOCAL = sv.LOCAL/'map_motion'


def source():
    return stamps('inputs.py ../trail_vote/choice.json ../trail_vote/observations.py '
                  '../trail_vote/replay.py ../trail_vote/handoff.py ../trail_vote/vote.py '
                  '../outage/cache.py ../outage/guard.py ../uah_trial/tracker.py '
                  '../uah_trial/landings.py ../uah_trial/plan.py ../field16/prepare.py')


def path(i):
    return LOCAL/('input-'+cache.name(i))


def radio(level, velocity, events):
    z = np.zeros((len(level), 12), complex)
    w = np.zeros(z.shape)
    carry = 0j
    for k, (f, step) in enumerate(zip(level, velocity, strict=True)):
        carry = .45*carry+.55*step
        if k in events:
            value = tracker.evidence(events[k], f, carry)
            if value is not None:
                centres, p, confidence = value
                z[k, :len(p)] = centres
                w[k, :len(p)] = p*confidence
    return z, w


def generate(i):
    cv2.setNumThreads(1)
    a = prepare.load(i) | stress.load(i)
    raw, _, events = cache.load(i)
    np.testing.assert_array_equal(a['t'], raw['t'])
    sets = dict(full=events, sparse=sensitivity.limited(a['t'], events, 30.), none={})
    sets.update({str(k): blackout.cycle(a['t'], events, k) for k in (0, 40, 80)})
    d = observations.load(i)
    r = predict.dataset(i)
    index = guard.atlas(SimpleNamespace(z=r['atlas'], floor=r['floor']))
    v, f = a['velocity'], a['none'][:, 2]
    variants = vote.hypotheses(d, f, v, a['turn'])
    out = {k:a[k] for k in ('velocity', 'rise', 'turn', 'quality', 'heading', 't', 'relative')}
    out.update(launch=np.asarray(complex(*xy(a['start'][None], a['origin'])[0])),
               gps=raw['gps'], floor=f, mag=variants['temporal'][0], power=variants['temporal'][1],
               ranked=variants['ranked'][0], weight=variants['ranked'][1])
    out['wifi'], out['support'] = radio(f, v, events)
    omit = None if i in cache.REG else i[0]
    with sv.data() as z:
        diagram = plan.build(z, a['origin'])
        out['cores'] = landings.symbols(z, diagram, a['origin'], omit)
        out['centres'] = np.array([diagram.layers[k].centre for k in range(4)])
    selection = policy.selected()
    for mode in MODES:
        age = a[mode+'_age']
        np.testing.assert_array_equal(age, sensitivity.age(a['t'], sets[mode]))
        np.testing.assert_array_equal(a[mode][:, 2], f)
        ref = replay.controls(d, index, a[mode], age, v)
        out[mode] = handoff.render(selection, ref['cross_guard'], age, v, variants)
        out[mode+'_age'] = age
    np.savez(path(i), **out)
    print('Prepared', i, len(f), len(out['cores']), flush=True)
    return path(i).name, sv.train.digest(path(i))


def load(i):
    group = 'development' if i in sv.ALL else 'regression'
    meta = sv.train.jsonfile(LOCAL/(group+'.json'))
    p = path(i)
    if meta['source'] != source() or meta['data'][p.name] != sv.train.digest(p):
        raise ValueError('Changed replay input')
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def main(group):
    ids = replay.replay.ids(group)
    sv.private(LOCAL)
    src = source()
    with ProcessPoolExecutor(max_workers=3) as pool:
        files = dict(pool.map(generate, ids))
    if source() != src:
        raise ValueError('Changed during preparation')
    sv.train.dump(LOCAL/(group+'.json'), dict(source=src, data=files))


if __name__ == '__main__':
    main(sys.argv[1])
