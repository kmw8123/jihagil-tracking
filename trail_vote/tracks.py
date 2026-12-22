"""Up to four different position hypotheses, registered across 24 seconds."""
import numpy as np

STEP = 4
COUNT = 13
SPAN = STEP*(COUNT-1)
SLOTS = 4
COLUMNS = ('peak', 'share', 'other', 'mass', 'total', 'maximum', 'winner',
           'rms', 'spread', 'tight', 'ticks', 'recent', 'middle', 'distant',
           'nearest_age', 'oldest', 'age', 'metres', 'span', 'straight',
           'speed_error', 'angle_error', 'travel', 'dominance', 'support_gap',
           'pair_mass', 'live_pairs', 'missing_motion')


def features(centres, powers, motion, arc):
    """Per sample, 13 frames x 4 locations projected to the current time."""
    n = len(centres)
    k = SLOTS
    lag = np.arange(COUNT)[None, :]*STEP*.5
    z = (centres+motion[:, :, None]).reshape(n, -1)
    # Combine repeated matches softly. A stop does not add travelled metres.
    conf = powers**1.45
    discount = np.exp(-lag/16.)/(1.+(arc/20.)**2)
    wt = (conf*discount[:, :, None]).reshape(n, -1)
    d = abs(z[:, :, None]-z[:, None, :])
    support = np.einsum('nij,nj->ni', np.exp(-.5*(d/3.6)**2), wt)
    support[wt < .0004] = 0.
    all_support = support.copy()
    level = np.arange(n)
    out = np.zeros((n, k), complex)
    feat = np.zeros((n, k, len(COLUMNS)), 'f4')
    available = np.zeros((n, k), bool)
    for j in range(k):
        best = support.argmax(1)
        peak = support[level, best]
        active = peak > .003
        h = wt*np.exp(-.5*(d[level, best]/3.6)**2)
        total = h.sum(1).clip(1.e-8)
        centre = (h*z).sum(1)/total
        dist = abs(z-centre[:, None])
        other = np.where(dist > 6., all_support, 0.).max(1)
        support[dist <= 6.] = 0.
        out[:, j] = np.where(active, centre, 0.)
        available[:, j] = active
        kernel = h.reshape(n, COUNT, k)
        by_time = kernel.sum(2)
        present = by_time >= np.maximum(.003, total[:, None]*.035)
        close = by_time/(.02+conf.sum(2)*discount)
        # How much does the location implied by old matches disagree with
        # the location implied by newer ones? Use only within-window motion.
        coords = (kernel*centres).sum(2)/by_time.clip(1.e-8)
        pair = by_time[:, :-1]*by_time[:, 1:]
        pair_mass = pair.sum(1)
        live_pairs = (present[:, :-1] & present[:, 1:]).sum(1)
        pair /= pair_mass[:, None].clip(1.e-8)
        observed = -np.diff(coords, axis=1)
        expected = np.diff(motion, axis=1)
        speed = abs(observed-expected)
        angle = (observed*expected.conj()).real/(abs(observed)*abs(expected)).clip(.1)
        quality = np.column_stack((peak, total/(.01+wt.sum(1)), other, total,
                wt.sum(1), h.max(1), by_time.max(1), np.sqrt((h*dist**2).sum(1)/total),
                (h*dist).sum(1)/total, (h*(dist<2.)).sum(1)/total,
                present.sum(1), by_time[:, :3].sum(1), by_time[:, 3:7].sum(1),
                by_time[:, 7:].sum(1), np.where(present, lag, 26.).min(1),
                (lag*present).max(1), (by_time*lag).sum(1)/total, (arc*present).max(1),
                (abs(motion)*present).max(1), (abs(motion)*by_time).sum(1)/total,
                (speed*pair).sum(1), ((1.-angle)*pair).sum(1), (arc*by_time).sum(1)/total,
                close.mean(1), peak-other, pair_mass, live_pairs, live_pairs == 0))
        feat[:, j] = np.where(active[:, None], np.round(quality, 5), 0.)
    return out, feat, available


def history(peaks, levels, velocity, at=None):
    """All output rows are left-aligned to a half-second display clock."""
    z, p = peaks
    n = len(velocity)
    if (not n or z.shape != (n, SLOTS) or p.shape != z.shape or levels.shape != (n,)
            or not all(np.isfinite(v).all() for v in (z, p, velocity)) or np.any(p < 0.)):
        raise ValueError('Invalid observation stream')
    if at is None:
        at = np.arange(n)
    at = np.asarray(at, int)
    if at.ndim != 1 or not len(at) or np.any((at < 0) | (at >= n)):
        raise ValueError('Unknown tick')
    index = np.arange(n)
    reset = np.r_[True, np.diff(levels) != 0.]
    start = np.maximum.accumulate(np.where(reset, index, 0))
    path = np.cumsum(velocity)
    arc = np.cumsum(abs(velocity))
    chunks = []
    for a in range(0, len(at), 96):
        i = at[a:a+96, None]
        j = i-STEP*np.arange(COUNT)
        valid = (j >= start[i]) & np.isfinite(levels[i])
        j = np.maximum(j, 0)
        chunks.append(features(z[j], p[j]*valid[:, :, None], path[i]-path[j], arc[i]-arc[j]))
    return tuple(np.concatenate(rows) for rows in zip(*chunks, strict=True))


def score(tree, x, valid):
    if x.shape != valid.shape+(len(COLUMNS),):
        raise ValueError('Changed feature dimensions')
    p = np.zeros(valid.shape)
    flat = x[valid]
    if len(flat):
        p[valid] = np.concatenate([tree.predict(flat[i:i+768])
                                   for i in range(0, len(flat), 768)]).clip(0., 1.)
    return p
