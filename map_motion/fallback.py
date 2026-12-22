"""Post-hoc control experiment, motivated by loss during fresh reception."""
from collections import deque
import numpy as np
from route_transfer.online import cap

NAMES = ('delay', 'learned', 'gated')


def clip(x):
    return min(1., max(0., x))


def delay(age, elapsed):
    if np.isnan(age) or age < 0 or not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Bad radio clock')
    return clip((min(age, elapsed)-30.)/15.)


class Evidence:
    def __init__(self):
        self.buffer = deque(maxlen=24)
        self.prev = None
        self.elapsed = 0.

    def tick(self, age, old, new, conf, power, rise):
        d = new-old
        diff = abs(d)
        self.elapsed += .5
        if (not np.isfinite(d) or not np.isfinite(conf).all() or not np.isfinite(power).all()
                or not 0 <= rise <= 1):
            raise ValueError('Bad evidence')
        if self.prev is None:
            self.prev = old, new
        a,b = self.prev
        self.prev = old,new
        stale = delay(age, self.elapsed)
        self.buffer.append([abs(old-a), abs(new-b), abs(d-(b-a)), conf[0], conf[1],
                            max(power), rise, float(age == 0.)])
        u,v,g,peak,rival,mag,height,heard = np.mean(self.buffer, axis=0)
        time = clip(min(age,self.elapsed)/30.)
        gap = clip(diff/15.)
        return stale, np.array([time, stale, gap, u, v, g, peak, rival, mag, height, heard,
                               gap*stale, peak*stale, time*mag, gap*mag, peak-rival])


def features(a, mode, grid, peaks):
    state = Evidence()
    base = a[mode]
    if not np.array_equal(base[:,2],grid[:,2]):
        raise ValueError('Different floors')
    cur = base[:,0]+1j*base[:,1]
    new = grid[:,0]+1j*grid[:,1]
    times, x = zip(*(state.tick(*row) for row in zip(a[mode+'_age'],cur,new,peaks,
                                                    a['power'],a['rise'],strict=True)))
    return np.array(times), np.array(x)


def fit(x,y):
    """L2 logistic regression with shared unknown-class examples given no gradient."""
    from sklearn.linear_model import LogisticRegression
    if not np.isfinite(x).all() or not np.isin(y,[-1,0,1]).all():
        raise ValueError('Invalid preference labels')
    used = y != 0
    x = x[used]
    if min((y == -1).sum(), (y == 1).sum()) < 10:
        raise ValueError('Too few reversals')
    mean,scale = x.mean(0),x.std(0).clip(.08)
    trained = LogisticRegression(C=.06, max_iter=500, tol=1.e-9).fit((x-mean)/scale, y[used])
    beta = trained.coef_[0]/scale
    bias = float(trained.intercept_[0]-mean @ beta)
    weights = np.r_[bias, beta]
    np.testing.assert_allclose(trained.predict_proba((x-mean)/scale)[:,1],
                               probability(x, weights), atol=1.e-12, rtol=0.)
    return weights


def probability(x, coef):
    if not np.isfinite(x).all() or not np.isfinite(coef).all():
        raise ValueError('Non-finite predictor')
    return 1./(1.+np.exp(-np.clip(coef[0]+x @ coef[1:],-30.,30.)))


def follow(old, grid, w):
    if not np.isfinite(w).all() or np.min(w) < 0. or np.max(w) > 1.:
        raise ValueError('Invalid gain')
    last = None
    result = np.empty_like(old)
    for i,(before,after,weight) in enumerate(zip(old,grid,w,strict=True)):
        origin = complex(*before[:2])
        target = origin+(complex(*after[:2])-origin)*weight
        if last is None or abs(last-target) <= 1.5:
            last = target
        else:
            last += cap(target-last,1.5)
        result[i] = last.real, last.imag, before[2]
    return result


def render(a, mode, grid, peaks, coef):
    t,x = features(a, mode, grid, peaks)
    gain = np.clip((probability(x,coef)-.30)/.40,0.,1.)
    return {k:follow(a[mode],grid,w) for k,w in zip(NAMES,(t,gain,gain*t),strict=True)}
