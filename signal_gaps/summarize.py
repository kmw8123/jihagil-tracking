"""Aggregate validation-only evidence. No trajectories or individual sensor samples are saved."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .measure import jobs, measure

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'route_vote'/'realtime.json'


def median(values):
    x = values[np.isfinite(values)]
    return round(float(np.median(x)), 3) if len(x) else None


def basic(a):
    e, same, miss = a['err'], a['same'], a['xy_only']
    return dict(references=len(e), pass5=int(a['joint'].sum()),
                pass3=int((same & (e <= 3.)).sum()), floor_count=int(same.sum()),
                wrong_xy_only=int(miss.sum()), wrong_floor_only=int((~same & (e <= 5.)).sum()),
                wrong_both=int((~same & (e > 5.)).sum()), changes_joint=int((a['joint'] & a['changed']).sum()),
                median_m=median(e), p90_m=round(float(np.percentile(e, 90)), 3),
                n_xy_only_following_xy_miss=int((miss & a['prev_bad']).sum()),
                n_xy_only_followed_by_hit=int((miss & a['next_joint']).sum()))


def sequence_report(s):
    # No reconnection to the next file and no assumption that a missing next marker is a miss.
    def n(x):
        return int(np.count_nonzero(x))
    prev, floor, wait = s['prev_bad'], s['prev_floor_bad'], s['wait_marks']
    return dict(
        markers=len(prev),
        previous=dict(start=n(s['first']), pass5=n(~prev & ~floor & ~s['first']),
                      xy_only=n(prev & ~floor), floor_only=n(~prev & floor), both=n(prev & floor)),
        following=dict(end=n(s['last']), pass5=n(s['next_joint']),
                       xy_only=n(s['next_bad'] & ~s['next_floor_bad']),
                       floor_only=n(~s['next_bad'] & s['next_floor_bad']),
                       both=n(s['next_bad'] & s['next_floor_bad'])),
        streak_members=dict(single=n(s['streak'] == 1), two=n(s['streak'] == 2),
                            three_or_more=n(s['streak'] >= 3)),
        next_xy_hit=dict(one=n(wait == 1), two=n(wait == 2), later=n(wait >= 3),
                         not_observed=n(wait == -1), median_seconds=median(s['wait_seconds'])),
        next_interval_seconds=median(s['next_seconds']),
        five_to_seven=n(s['err'] <= 7.), seven_to_fifteen=n((s['err'] > 7.) & (s['err'] <= 15.)),
        over_fifteen=n(s['err'] > 15.), changed=n(s['changed']), after_change=n(s['after_change']),
        before_change=n(s['next_change']), similar_residual_45deg=n(prev & (s['residual_angle'] <= 45.)))


def evidence(s):
    n = lambda a: int(np.count_nonzero(a))
    # Apply a fixed precedence so each mark contributes once.
    raw, prior, now, any3 = s['local'] <= 5., s['prior'] <= 5., s['top_now'], s['top_history']
    base = ~raw & ~any3
    parts = dict(local_in_5m=n(raw), current_vote=n(~raw & now),
                 historical_vote=n(~raw & ~now & any3), prior_only=n(base & prior),
                 none=n(base & ~prior))
    assert sum(parts.values()) == len(raw)
    return dict(partition=parts, before_smooth_in_5m=n(s['before_smooth'] <= 5.), prior_in_5m=n(prior), grid_in_5m=n(s['grid']),
                current_top3_in_5m=n(now), top3_with_history_in_5m=n(any3),
                grid_missing_when_none=n(base & ~prior & ~s['grid']))


def movement(s):
    count = lambda x: int(np.count_nonzero(x))
    long = s['dist'] >= 5.
    ahead = long & (s['along'] >= s['cross'])
    behind = long & (s['along'] < -s['cross'])
    lateral = long & ~ahead & ~behind
    result = dict(n=len(long), interval_s=median(s['dt']), xy_error_m=median(s['err']),
                  chord_m=median(s['dist']), step_chord_m=median(s['step_dist']),
                  step_sum_m=median(s['travel']), step_error_m=median(s['step_err']),
                  step_within_5m=count(s['step_err'] <= 5.), track_error_m=median(s['track_err']),
                  comparable=count(long), behind=count(behind), ahead=count(ahead), lateral=count(lateral),
                  nearer_previous=count(s['prev_closer']), nearer_next=count(s['next_closer']),
                  turn_observed=count(np.isfinite(s['turn'])), turn_at_least_60=count(s['turn'] >= 60.))
    for name in ['step_angle', 'track_angle']:
        x = s[name]
        result[name] = dict(n=count(np.isfinite(x)), median_deg=median(x), over45=count(x > 45.))
    return result


def reception(s):
    n = len(s['err'])
    ticks = int(s['ticks'].sum())
    result = dict(markers=n, covered_ticks=ticks, mag_async=int(s['mag_async'].sum()),
                  mag_range=int(s['mag_range'].sum()), mag_gravity=int(s['mag_gravity'].sum()))
    for key in ('wifi', 'ble', 'radio', 'mag', 'any', 'imu', 'pressure'):
        m = s[key+'_ticks']
        result[key] = dict(missing_now=int((~s[key]).sum()), empty_intervals=int((m == 0).sum()),
                           some_gap=int((m < s['ticks']).sum()), missing_ticks=int(ticks-m.sum()))
    for key in ('wifi', 'ble', 'gps'):
        r = s[key+'_receipts']
        result[key+'_receipts'] = dict(none=int((r == 0).sum()),
                                       per_min=round(120*int(r.sum())/ticks, 2) if ticks else None)
    return result


def select(a, cond):
    return {k: v[cond] for k, v in a.items()}


def detail(a):
    return dict(motion=movement(a), signals=reception(a), evidence=evidence(a))


def summary(rows):
    base = json.loads(BASE.read_text('utf8'))
    if [(yr, 'validation', i) for yr, i, _ in rows] != jobs():
        raise ValueError('Incomplete validation roster')
    records, groups = {}, {}
    for yr, i, r in rows:
        report = basic(r)
        report.update(mag_missing=int((~r['mag']).sum()), max_xy_streak=int(r['streak'].max()))
        records[f'{yr}-{i:03}'] = report
    for yr in ('all', *dict.fromkeys(row[0] for row in rows)):
        same_site = [r for y, _, r in rows if yr in ('all', y)]
        a = {k: np.concatenate([r[k] for r in same_site]) for k in same_site[0]}
        metrics = basic(a)
        for k, v in metrics.items():
            if k in base[yr] and v != base[yr][k]:
                raise ValueError((yr, k, v, base[yr][k]))
        miss = a['xy_only']
        x = select(a, miss)
        groups[yr] = dict(metrics=metrics, n_records=len(same_site),
                          affected_records=sum(int(r['xy_only'].any()) for r in same_site),
                          longest_xy_streak=int(a['streak'].max()), sequence=sequence_report(x),
                          xy_only=detail(x), joint=detail(select(a, a['joint'])))
        if yr == 'all':
            for name, test in [('onset', ~x['prev_bad']), ('continued', x['prev_bad']),
                               ('change', x['changed']), ('mag_missing', ~x['mag'])]:
                subset = select(x, test)
                groups[yr][name] = dict(sequence=sequence_report(subset), **detail(subset))
    return dict(by_group=groups, records=records)


def main():
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = summary(list(pool.map(measure, jobs())))
    f = HERE/'evidence.json'
    if f.exists():
        if json.loads(f.read_text('utf8')) != result:
            raise RuntimeError('Output changed, review before replacing the reference')
    else:
        f.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')
    print(result['by_group']['all']['metrics'])


if __name__ == '__main__':
    main()
