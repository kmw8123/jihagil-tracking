"""No file I/O. Arithmetic for future clock-certified distance windows, tested on synthetic data."""
import numpy as np

from .model import DT


def aligned_windows(t, speed, eligible, reference, seconds, *, clock_error_bound_s=None):
    """Caller must first establish a shared zero independently of both outputs."""
    if not isinstance(clock_error_bound_s, (int,float)) or isinstance(clock_error_bound_s, bool) or not (
            0 <= clock_error_bound_s <= .125):
        raise ValueError("No independent clock bound")
    if seconds not in (5, 10, 30):
        raise ValueError("Unregistered window")
    if not (len(t) == len(speed) == len(eligible) and eligible.dtype == bool and
            np.array_equal(t, DT * np.arange(1, len(t) + 1))):
        raise ValueError("Invalid model clock or missing mask")
    rt, rv = reference.T
    if not (len(rt) >= 2 and np.isfinite(rt).all() and rt[0] == 0 and np.all(np.diff(rt) > 0)):
        raise ValueError("Unaligned reference")
    errors = []
    missing = invalid = 0
    count = int(np.floor(rt[-1]/seconds))
    width = int(seconds / DT)
    for i in range(count):
        a, b = i*seconds, (i+1)*seconds
        lo, hi = np.searchsorted(rt, a, side='right')-1, np.searchsorted(rt, b)+1
        times, values = rt[lo:hi], rv[lo:hi]
        if (not np.isfinite(values).all() or np.any(values < -.001) or
                np.any(np.diff(times) > .05 + 1e-10)):
            invalid += 1
            continue
        interval = slice(i*width, (i+1)*width)
        v = speed[interval]
        if len(v) != width or not eligible[interval].all() or not np.isfinite(v).all():
            missing += 1
            continue
        grid = np.r_[a, times[(times > a) & (times < b)], b]
        truth = np.interp(grid, times, np.maximum(0., values))
        errors.append(float(DT * v.sum() - np.trapezoid(truth,grid)))
    return errors, invalid, missing
