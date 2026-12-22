"""Keep all original candidates. Admit only additional positions from junction retrieval."""
import numpy as np
from sequence_match import policy
from signal_sequence import control


def new_slots(old, new):
    # An existing valid place cannot give a second vote solely because its cost changed.
    equal = abs(new['z'][:, :, None] - old['z'][:, None, :]) <= 1.e-6
    duplicate = np.any(equal & (old['score'][:, None, :] > 0), axis=2)
    return (new['score'] > 0) & ~duplicate


def select(first, second):
    """An additional request can never invalidate an existing strict correction."""
    tick = np.arange(len(first['strict'])) % 2 == 0
    use = tick & first['strict']
    eligible = tick & second['strict']
    fallback = eligible & ~use
    larger = eligible & use & (second['expected'] > first['expected'])
    return dict(primary=use, fallback=fallback, higher=fallback | larger)


def merge(s, v, first, second):
    mask = select(first, second)
    views = {}
    for name in ('fallback', 'higher'):
        use = mask[name]
        target = np.where(use, second['goal'], first['goal'])
        views[name] = control.follow(s, v, target, mask['primary'] | use, blend=.8, limit=12., hold=4)
    return views, mask


def replay(s, v, old, new, primary, models):
    # Each ranker sees its normal context. Never train on or pool the two sets of votes.
    raw = policy.assess(s, v, new, models)
    slots = new_slots(old, new)
    added = dict(new, score=np.where(slots, new['score'], 0.))
    additive = dict(score=np.where(slots, raw['score'], 0.), gain=np.where(slots, raw['gain'], -2.))
    ref, original, first = policy.choose(s, v, old, primary)
    alt, _, second = policy.choose(s, v, added, additive)
    views, masks = merge(s, v, first, second)
    views['baseline'] = original['strict']
    return views, masks, dict(baseline=ref, extra=alt)
