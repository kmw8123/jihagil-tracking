"""Small shared regression on windows of completed seconds. No global yaw or position."""
import numpy as np

LENGTHS = (3, 5)
FOLDS = tuple(range(4))
WIDTHS = (3, 8, 11)
PENALTIES = (.01, .1, 1., 10.)


def features(speed, angle, local, average):
    """Input rows contain h consecutive predicted speeds, directions and subsecond phases."""
    if (speed.ndim != 2 or speed.shape[1] not in LENGTHS or speed.shape != angle.shape
            or local.shape != speed.shape+(10,) or average <= 0 or (speed < 0).any()
            or not all(np.isfinite(x).all() for x in (speed, angle, local, average))
            or not np.allclose(abs(angle), 1., atol=1.e-6, rtol=0.)):
        raise ValueError('Bad inertial window')
    v = speed*angle
    base = abs(v.sum(1))
    total = speed.sum(1)
    equal = abs(angle.sum(1))
    cancel = 1.-base/total.clip(1.e-8)
    change = abs(np.diff(angle, axis=1)).mean(1)
    # Smooth the course in this closed window only. Never revise an earlier output.
    pad = np.pad(angle, ((0, 0), (1, 1)), mode='edge')
    smooth = pad[:, :-2] + 2.*angle + pad[:, 2:]
    softer = abs((speed*smooth/np.maximum(abs(smooth), 1.e-8)).sum(1))
    # The ten subsecond phases are already expressed relative to the 1 s course.
    phase = local/np.maximum(1.e-8, abs(local))
    sub = phase.mean(2)
    curve = abs((v*sub).sum(1))
    early = abs((v*phase[:, :, :5].mean(2)).sum(1))
    late = abs((v*phase[:, :, 5:].mean(2)).sum(1))
    x = np.c_[base, cancel, change, equal*speed.mean(1)-base, equal*average-base,
              speed.std(1), softer-base, abs(np.diff(speed, axis=1)).mean(1),
              curve-base, late-early, 1.-abs(sub).mean(1)]
    return x, dict(speed=base, rotate=equal*average, distance_sum=total)


def blocks(start, end):
    """Assign whole seconds to four ordered blocks after the fixed starting epoch."""
    if start < 1 or end < start+20:
        raise ValueError('Unknown or short session')
    return tuple(np.array_split(np.arange(start, end), len(FOLDS)))


def training_mask(parts, held, n):
    """Purge a neighbouring second around each omitted block for the 2 s speed features."""
    if any(f not in FOLDS for f in held):
        raise ValueError('Invalid block')
    mask = np.zeros(n, bool)
    mask[np.concatenate(parts)] = True
    for i in held:
        mask[max(0, parts[i][0]-1):parts[i][-1]+2] = False
    return mask


def weights(groups):
    # Give equal mass to each of the two recordings at each duration.
    labels, idx, n = np.unique(groups, return_inverse=True, return_counts=True)
    if len(labels) != 4:
        raise ValueError('Missing session or duration')
    return .25/n[idx.ravel()]


def fit(x, residual, groups, width, penalty):
    """Huber regression on training residuals, with an unpenalized intercept."""
    if (width not in WIDTHS or penalty not in PENALTIES or x.shape != (len(groups), WIDTHS[-1])
            or residual.shape != (len(groups),) or not np.isfinite(x).all()
            or not np.isfinite(residual).all()):
        raise ValueError('Bad fit data')
    w = weights(groups)
    x = x[:, :width]
    mean = w @ x
    scale = np.sqrt(w @ ((x-mean)**2)).clip(.01)
    X = np.c_[np.ones(len(w)), (x-mean)/scale]
    ridge = np.diag(np.r_[0., np.full(width, penalty)])
    beta = np.zeros(width+1)
    for _ in range(15):
        r = residual-X@beta
        robust = w/np.maximum(1., abs(r)/.30)
        gram = X.T*robust
        beta = np.linalg.solve(gram@X+ridge, gram@residual)
    return dict(width=width, penalty=penalty, mean=mean.tolist(), scale=scale.tolist(),
                beta=beta.tolist())


def apply(x, model):
    a = np.asarray(model['beta'])
    v = (x[:, :model['width']]-model['mean'])/model['scale']
    delta = (a[0]+v@a[1:]).clip(-1., 1.)
    return np.maximum(0., x[:, 0]+delta)
