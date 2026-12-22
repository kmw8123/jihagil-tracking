"""Retrospective diagnostics for no-Wi-Fi failures. Never used for inference."""
import numpy as np
from field16 import assessment, check
from map_motion import compute, diagnose, inputs, motion, policy, returning, surface
from tracking.train import xy
from . import HERE, stamps

LAGS = (10, 20, 40, 60)  # 5, 10, 20, 30 seconds
FAMILIES = ('all', 'hit', 'empty', 'available')


def source():
    return stamps('causes.py ../map_motion/inputs.py ../map_motion/compute.py '
                  '../map_motion/returning.py ../map_motion/preference.json ../map_motion/fallback.py '
                  '../map_motion/diagnose.py ../map_motion/motion.py ../map_motion/surface.py '
                  '../map_motion/stride.json ../map_motion/audit.json ../field16/assessment.py '
                  '../field16/check.py ../field16/model.py ../tracking/train.py')


def vectors(actual, estimate, changed):
    """Separate chord-length and angular errors, with a known anchor at each marker."""
    if (actual.ndim != 1 or estimate.shape != actual.shape or changed.shape != actual.shape
            or not np.isfinite(actual).all() or not np.isfinite(estimate).all()):
        raise ValueError('Invalid displacement arrays')
    truth, length = abs(actual), abs(estimate)
    error = abs(actual-estimate)
    diff = abs(truth-length)
    valid = ~changed & (truth >= 5.) & (length > 1.e-8)
    unit = estimate/np.maximum(length,1.e-8)
    return dict(valid=valid, v_error=error, length_error=diff,
                angle=abs(np.angle(estimate*actual.conj(), deg=True)), raw=error <= 5.,
                exact_length=abs(actual-truth*unit) <= 5., exact_angle=diff <= 5.)


def older(k, target, same, levels, path, pairs):
    """Score historical candidates transported with inertial motion. No target in proposals."""
    ticks = np.arange(len(levels))
    start = np.maximum.accumulate(np.where(np.r_[True, np.diff(levels) != 0],ticks,0))
    centre = np.zeros(len(k), bool)
    bank = np.zeros(len(k), bool)
    for lag in LAGS:
        j = np.maximum(0,k-lag)
        allowed = (k-lag >= start[k]) & same
        motion_delta = path[k]-path[j]
        for z, active in pairs:
            valid = active[j] & allowed[:,None]
            for angle in (0., -20., 20.):
                point = z[j]+np.exp(1j*np.deg2rad(angle))*motion_delta[:,None]
                ok = (valid & (abs(point-target[:,None]) <= 5.)).any(1)
                bank |= ok
                if angle == 0.:
                    centre |= ok
    return centre, bank


def predict(group,i,coef):
    a = inputs.load(i)
    if not np.isposinf(a['none_age']).all():
        raise ValueError('Unexpected radio reception')
    views, pos = compute.results(group,'blended',i,'none')
    display = returning.Bridge(coef)
    stream = zip(a['none'],views['grid'],a['none_age'],pos[1],a['power'],a['rise'],strict=True)
    out = np.array([display.tick(*row)[1] for row in stream])
    state = motion.Motion(surface.surface(a).angle, motion.coefficients(i))
    data = zip(a['heading'],a['velocity'],a['turn'],a['rise'],strict=True)
    step = np.array([np.mean(state.tick(*u)) for u in data])
    return a, out, pos, diagnose.baseline(i), np.cumsum(step)


def analyze(label, record, radius):
    _, _, t, origin, y = label
    a, out, grid, magnetic, path = record
    np.testing.assert_array_equal(t, a['t'])
    np.testing.assert_array_equal(out[:,2], a['floor'])
    if len(radius) != len(y)-1:
        raise ValueError('Coverage length mismatch')
    prev = diagnose.candidates(t,origin,y,a['floor'],magnetic).any(1)
    peaks = diagnose.candidates(t,origin,y,a['floor'],grid,.02)
    k = t.searchsorted(y[1:,0],side='right')-1
    right = y[1:,3] == a['floor'][k]
    e,n = xy(y,origin).T
    truth = e+1j*n
    target = truth[1:]
    error = abs(out[k,0]+1j*out[k,1]-target)
    if not np.isfinite(error).all():
        raise ValueError('Incomplete stream')
    earlier = np.r_[0.,error[:-1]]
    hit = right & (error <= 5.)
    any_candidate = peaks.any(1) | prev
    changed = np.diff(y[:,3]) != 0.
    steps = np.diff(np.r_[0j,path[k]])
    chords = vectors(np.diff(truth),steps,changed)
    older_hit, rotated = older(k,target,right,a['floor'],path,
                             [(magnetic[0],magnetic[1] > 0.),(grid[0],grid[1] > .02)])
    cores = a['cores']
    near_core = ((abs(target[:,None]-cores) <= 5.).any(1))
    return dict(all=np.ones(len(hit),bool),hit=hit,empty=~hit & ~any_candidate,
                available=~hit & any_candidate, magnetic=prev,grid=peaks.any(1),top=peaks[:,0],
                floor=right, survey=radius <= 5., inherited=earlier > 5.,
                earlier=earlier,error=error,changed=changed,near_core=near_core,
                older=older_hit,rotated=rotated,**chords)


def median(values):
    return round(float(np.median(values)),3) if len(values) else None


def summarize(rows):
    x = {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    result = {}
    if not np.all(x['hit'].astype(int)+x['empty']+x['available']==1):
        raise ValueError('Overlapping or incomplete error sets')
    for name in FAMILIES:
        m = x[name]
        v = x['valid'] & m
        on_floor = ~x['changed'] & m
        changed = x['changed'] & m
        retained = x['inherited'] & m
        out = {k:int((m & x[k]).sum()) for k in ('floor','survey','inherited','changed',
                'magnetic','grid','top','older','rotated')}
        result[name] = dict(n=int(m.sum()),**out,
            median_previous_m=median(x['earlier'][m]),median_error_m=median(x['error'][m]),
            same_level=int(on_floor.sum()),same_inherited=int((on_floor & retained).sum()),
            change_near_core=int((changed & x['near_core']).sum()),
            vector=dict(n=int(v.sum()),pass5=int((x['raw'] & v).sum()),
                perfect_length=int((x['exact_length'] & v).sum()),
                perfect_bearing=int((x['exact_angle'] & v).sum()),
                median_m=median(x['v_error'][v]),median_abs_length_error_m=median(x['length_error'][v]),
                median_bearing_deg=median(x['angle'][v])))
    return result


def run(group):
    coef = np.array(policy.read('preference')['coefficients'])
    histories = {i:predict(group,i,coef) for i in compute.ids(group)}
    labels = assessment.labels(group)
    distances = check.survey_range(labels)
    start, rows = 0,[]
    for i,label in labels.items():
        count = len(label[4])-1
        rows.append(analyze(label,histories[i],distances[start:start+count]))
        start += count
    if start != len(distances):
        raise ValueError('Coverage index mismatch')
    result = summarize(rows)
    if group == 'regression':
        control = policy.read('audit')['modes']['none']
        checks = control['candidates']['new_miss']
        if (result['hit']['n'] != control['scores']['pass5']
                or result['available']['n'] != checks['either']
                or result['empty']['n'] != checks['n']-checks['either']):
            raise ValueError('Different no-radio measurements')
    return result


def main():
    src = source()
    reports = {p:run(p) for p in ('development','regression')}
    if src != source():
        raise ValueError('Inputs changed during diagnostic')
    inputs.sv.train.dump(HERE/'causes.json',dict(source=src,**reports))
    for group, row in reports.items():
        print(group, {k:v['n'] for k,v in row.items()})


if __name__ == '__main__':
    main()
