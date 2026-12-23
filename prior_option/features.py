"""history_rank.estimator.evidence with one extra, same-floor candidate (last column)."""
import numpy as np
from history_rank.estimator import coord, segments


def evidence(s, view, v, z, score, radio, ticks, prior):
    """Return local, rotation invariant hypotheses, features, valid mask.

    A past second may give at most one vote per hypothesis, even when all
    eight neighbouring cells share the same measurement.
    """
    ticks = np.asarray(ticks, dtype=int)
    if z.shape != ((len(v)+1)//2, 8) or z.shape != score.shape or view.shape != s.shape:
        raise ValueError('Bad signal history shape')
    if np.any(ticks < 0) or np.any(ticks >= len(v)):
        raise ValueError('Unknown tick')
    good, start = segments(s, view, v)
    u = np.cumsum(np.where(np.isfinite(v), v, 0j), dtype=complex)
    path = np.cumsum(np.where(np.isfinite(v), abs(v), 0.), dtype=float)
    shown, raw = np.nan_to_num(coord(view)), np.nan_to_num(coord(s))
    base = shown[ticks]
    begin = start[ticks]
    rows = np.arange(len(ticks))
    j = ticks[:, None]//2 - np.arange(8)
    idx = np.maximum(j, 0)
    ok = (2*j >= begin[:, None]) & good[ticks, None]
    q = np.where(ok[..., None] & np.isfinite(z[idx]) & np.isfinite(score[idx]),
                 np.clip(score[idx], 0., 1.), 0.)
    cloud = np.where(q > 0, z[idx]+(u[ticks, None]-u[2*idx])[..., None], base[:, None, None])
    best = np.argsort(-q, axis=2, kind='stable')
    preferred = np.take_along_axis(cloud, best, axis=2)
    rating = np.take_along_axis(q, best, axis=2)
    past = np.maximum(ticks[:, None]-np.array([4, 12, 24]), begin[:, None])
    drift = u[ticks, None]-u[past]
    predicted = shown[past]+drift
    recent = drift[:, 0]
    direction = np.where(abs(recent) > .6, recent, drift[:, 1])
    direction = direction / np.maximum(.01, abs(direction))
    # Cluster the highest-confidence hypothesis across recent seconds.
    peak = np.argmax(rating[:, :, 0]*.9**np.arange(8), axis=1)
    winner = preferred[rows, peak, 0]
    weight = q**2 * np.maximum(0., 1.-(abs(cloud-winner[:, None, None])/4.)**2)
    bestvote = np.argmax(weight, axis=2)[..., None]
    vote = np.take_along_axis(cloud, bestvote, axis=2)[:, :, 0]
    mass = np.max(weight, axis=2)*.9**np.arange(8)
    center = winner+((vote-winner[:, None])*mass).sum(1)/np.maximum(1.e-7, mass.sum(1))
    options = np.column_stack((base, raw[ticks], predicted[:, :2], center,
                               preferred[:, 0, :3], preferred[:, [1, 2, 4, 7], 0]))
    if prior.shape != view.shape:
        raise ValueError('Unaligned prior')
    p = prior[ticks]
    allowed = np.isfinite(p).all(1) & (p[:, 2] == view[ticks, 2]) & good[ticks]
    # Never expose invalid or different-level prior coordinates as training features.
    options = np.column_stack((options, np.where(allowed, coord(p), base)))
    valid = ((abs(options-base[:, None]) > .25) & good[ticks, None] &
             (ticks > begin)[:, None] & (abs(options-base[:, None]) < 100.))
    # Zero padding always equals base and can never trigger a correction.
    columns = []
    def add(*xs):
        columns.extend(x[:, None] if x.ndim == 1 else x for x in xs)

    def distance(anchor):
        d = options-anchor[:, None]
        rel = d*direction[:, None].conj()
        add(abs(d), rel.real, abs(rel.imag))

    distance(base)
    distance(raw[ticks])
    distance(center)
    distance(preferred[:, 0, 0])
    for k in range(3):
        distance(predicted[:, k])
        length = path[ticks]-path[past[:, k]]
        slip = predicted[:, k]-base
        add(abs(drift[:, k]), abs(drift[:, k])/np.maximum(.01, length),
            abs(slip), (slip*direction.conj()).real, ticks-past[:, k])
    # Joint agreement in the newest, trailing and older seconds.
    d = abs(options[:, :, None, None]-cloud[:, None, :, :])
    near = (q[:, None, :, :]*np.exp(-.5*(d/2.)**2)).max(-1)
    broad = (q[:, None, :, :]*np.exp(-.5*(d/5.)**2)).max(-1)
    rival = np.where(d >= 5., q[:, None, :, :], 0.).max(-1)
    for w in (slice(0, 1), slice(0, 3), slice(3, 8)):
        a = near[:, :, w].mean(-1)
        b = broad[:, :, w].mean(-1)
        add(a, b, a-a[:, :1], b-b[:, :1], rival[:, :, w].mean(-1),
            rating[:, w, 0].mean(-1), (rating[:, w, 0]-rating[:, w, 1]).mean(-1))
    add(near.max(-1), broad.max(-1), (near > .35).sum(-1),
        (broad > .35).sum(-1), mass.sum(1), ticks % 2,
        np.full(len(ticks), float(radio)))
    x = np.stack([np.broadcast_to(a, options.shape) for a in columns], axis=-1)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite features')
    return options, x.astype(np.float32), valid
