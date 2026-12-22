"""Exploratory cumulative XY errors on the same 15 synchronized OxIOD logs."""
from . import study as s
from .study import (np, sha256, HERE, ROOT, json, digest, BytesIO, OxfordCache,
                    threadpool_limits, ref, cv, bearing, motion)


def code():
    return s.stamp() | {k:digest(ROOT/k) for k in
                        ('axis_carry/results.json', 'axis_carry/DRIFT.md', 'axis_carry/drift.py')}


def correct(gyro, field, start):
    """Threshold the circular difference. Never blend across opposite headings."""
    if (field.shape != gyro.shape or not 1 <= start < len(gyro)
            or not np.isfinite(gyro).all() or not np.isfinite(field).all()):
        raise ValueError('Invalid phase stream')
    avg = s.recent(field)
    ref_phase = avg[start-1]
    valid = (abs(avg) >= .2) & (abs(ref_phase) >= .2)
    # Keep the phase continuous even across the ±pi cut. Above 40 degrees
    # there is no interpolation and the unit complex result is periodic.
    delta = np.angle(avg*ref_phase.conjugate())
    blend = np.where(valid, np.clip((np.degrees(abs(delta))-10.)/30., 0., 1.), 0.)
    return gyro*np.exp(1j*delta*blend), blend, valid


def adaptive(raw, start, weights):
    end = (len(raw)-1)//100
    a = raw[:100*end+1]
    t = np.arange(len(a))/100.
    acc = -9.80665*(a[:, 7:10]+a[:, 10:13])
    gyro = a[:, 4:7]
    field = a[1:, 13:16].reshape(end, 100, 3)
    x, valid = motion.bins(t, np.c_[acc, gyro], np.arange(1., end+1))
    if not valid.all():
        raise ValueError('Missing acceleration or gyro')
    speed = motion.predict(motion.signals(x), weights)
    axes = cv.project(np.c_[t, acc], np.c_[t, gyro], end)
    u = cv.relative(axes, start-1)[0]
    projected = np.sum(axes*field, axis=2).mean(1)
    adjusted, gain, ok = correct(u, projected.conj()/np.maximum(abs(projected), 15.), start)
    return speed*adjusted, gain, ok


def positions(q, start, rate, direction, views):
    """Every complete second after launch. There is no missing-data reset."""
    if (not np.isfinite(q).all() or not 1 <= start < (len(q)-1)//rate
            or abs(abs(direction)-1.) > 1.e-6):
        raise ValueError('Invalid reference or launch')
    truth = q[start*rate::rate] - q[start*rate]
    moves = np.diff(truth)
    report = {}
    for k, u in views.items():
        if len(u) != (len(q)-1)//rate or not np.isfinite(u).all():
            raise ValueError('Incomplete trajectory')
        v = direction*u[start:]
        report[k] = abs(np.cumsum(v)-truth[1:])
    report['stationary'] = abs(truth[1:])
    slices = {'early':slice(0, 30), 'middle':slice(30, 120), 'late':slice(120, None)}
    windows = {}
    for name, cut in slices.items():
        y = moves[cut]
        keep = abs(y) >= .5
        windows[name] = {k:(report[k][cut], cv.direction(direction*u[start:][cut][keep], y[keep]))
                         for k, u in views.items()}
    return report, windows


def stats(rows):
    keys = rows[0][0]
    pooled = {k:np.concatenate([r[0][k] for r in rows]) for k in keys}
    result = {}
    for k, d in pooled.items():
        if not np.isfinite(d).all() or len(d) != len(pooled['stationary']):
            raise ValueError('Unpaired positions')
        summary = dict(mae=ref.rounded(d.mean()), median=ref.rounded(np.median(d)),
                       p90=ref.rounded(np.percentile(d, 90)))
        for limit in (3, 5):
            summary['within'+str(limit)] = int((d <= limit).sum())
            summary['pct'+str(limit)] = round(100.*np.mean(d <= limit), 3)
        summary['gain_logs'] = sum(int(r[0][k].mean() < r[0]['gyro'].mean()) for r in rows)
        result[k] = summary
    intervals = {}
    for time in rows[0][1]:
        entries = {}
        for method in rows[0][1][time]:
            pos, yaw = [np.concatenate(a) for a in
                        zip(*(r[1][time][method] for r in rows), strict=True)]
            entries[method] = dict(xy_mae=ref.rounded(pos.mean()), yaw_mae=ref.rounded(yaw.mean()))
        intervals[time] = dict(n=len(pos), angle_n=len(yaw), scores=entries)
    gain = np.concatenate([r[2] for r in rows])
    useful = np.concatenate([r[3] for r in rows])
    if len(gain) != len(pooled['stationary']) or len(gain) != len(useful):
        raise ValueError('Lost update')
    counts = dict(missing=int((~useful).sum()), none=int(((gain == 0.) & useful).sum()),
                  partial=int(((gain > 0.) & (gain < 1.)).sum()), full=int((gain == 1.).sum()))
    return dict(n=len(gain), drift_gain=counts, errors_m=result, periods=intervals)


def run(reader, mode, control, angle, weights, seen):
    points, spans = [], []
    for imu, vi in s.permitted(reader, mode):
        raw = np.loadtxt(BytesIO(reader.read(imu)), delimiter=',')
        xy = np.loadtxt(BytesIO(reader.read(vi)), delimiter=',', usecols=(2, 3))
        if raw.shape != (len(xy), 16) or not np.isfinite(xy).all() or not np.isfinite(raw).all():
            raise ValueError('Incomplete streams')
        key = sha256(raw[:, 4:].astype('<f4').tobytes()).digest()
        if key in seen:
            raise ValueError('Repeated sensor stream')
        seen.add(key)
        q = xy[:, 0]+1j*xy[:, 1]
        valid = np.ones(len(q), bool)
        start, direction = s.launch(q, 100, valid)
        views, losses = s.ox_predict(raw, start, angle, weights)
        adjusted = adaptive(raw, start, weights)
        half = (len(raw)-1)//200
        early = adaptive(raw[:half*100+1], start, weights)
        for x, y in zip(adjusted, early, strict=True):
            np.testing.assert_allclose(x[:len(y)], y, atol=1.e-5, rtol=0.)
        views['adaptive'] = adjusted[0]
        points.append((*positions(q, start, 100, direction, views),
                       adjusted[1][start:], adjusted[2][start:]))
        spans.append(s.scores(mode, q, valid, 100, start, direction, views, losses))
    data = s.summarize(spans)
    comparison = {h:r['scores'].pop('adaptive') for h, r in data['intervals'].items()}
    turns = data['turn_deg'].pop('adaptive')
    if data != control:
        raise ValueError('Baseline drift')
    return dict(position=stats(points), adaptive_intervals=comparison, adaptive_turn_deg=turns)


def main():
    src = code()
    known = json.loads((HERE/'results.json').read_text('utf8'))
    report = json.loads(bearing.REPORT.read_text('utf8'))
    if known['source'] != s.stamp() or report['source'] != bearing.source():
        raise ValueError('Alignment inputs changed')
    reader = OxfordCache()
    weights = json.loads((ROOT/'carry_motion/full.json').read_text('utf8'))
    result, seen = {}, set()
    for mode, control in known['oxiod'].items():
        result[mode] = run(reader, mode, control, report['folds']['None']['radians'], weights, seen)
        print(mode, result[mode]['position']['n'], flush=True)
    if len(seen) != 15 or src != code():
        raise ValueError('Unexpected data or code')
    out = HERE/'drift.json'
    data = dict(source=src, oxiod=result)
    if out.exists():
        if json.loads(out.read_text('utf8')) != data:
            raise ValueError('Unexpected result drift')
    else:
        out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', 'utf8', newline='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
