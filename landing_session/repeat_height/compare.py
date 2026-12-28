"""Causal history with fixed survey candidates. Receipts remain in memory only."""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite, log
from statistics import median

SHIFTS = (-1000, -500, 0, 500, 1000, 1500, 2000)
MODES = ('strict', 'shared_allowed', 'same_direction', 'opposite_direction',
         'other_edge', 'peer_history')


@dataclass(frozen=True)
class Visit:
    start: int
    end: int
    key: int
    sign: int
    height: float


@dataclass(frozen=True)
class Past:
    visit: Visit
    residuals: dict


@dataclass(frozen=True)
class Trial:
    phone: str
    visit: Visit
    first: bool
    reversal: bool
    prior: dict
    reads: dict


def height(sign, p0, tail):
    """Return direction-normalized rise and an endpoint stability proxy."""
    if not isfinite(p0) or not isfinite(tail[-1]):
        return None, None
    h = sign * 8434.5 * log(p0 / tail[-1])
    if not all(isfinite(x) for x in tail):
        return h, None
    values = [8434.5 * log(tail[0] / x) for x in tail]
    return h, max(values) - min(values) <= .35 and abs(values[-1]) <= .12


def predict(past, current, phone):
    """Use only nominal observations from closed visits. None means survey only."""
    if any(x.visit.end > current.start for x in past):
        raise ValueError('Future observations in history')
    errors = {mode: [] for mode in MODES}
    if any(x.visit.key == current.key for x in past):
        for old in past:
            prev = old.visit
            same = prev.key == current.key
            observed = old.residuals.get(phone)
            if same and observed is not None:
                errors['shared_allowed'].append(observed)
            if prev.end == current.start:
                continue
            if same:
                others = [v for k, v in old.residuals.items() if k != phone]
                if others:
                    errors['peer_history'].append(median(others))
            if observed is None:
                continue
            if same:
                errors['strict'].append(observed)
                key = 'same_direction' if prev.sign == current.sign else 'opposite_direction'
                errors[key].append(observed)
            else:
                errors['other_edge'].append(observed)
    return {k: median(v) if v else None for k, v in errors.items()}


def replay(visits, phones, read):
    past, rows = [], []
    for visit in visits:
        old = [x.visit for x in past if x.visit.key == visit.key]
        reversal = bool(old and old[-1].end == visit.start and old[-1].sign != visit.sign)
        predictions = {phone: predict(past, visit, phone) for phone in phones}
        residuals = {}
        for phone in phones:
            reads = {dt: read(visit, phone, dt) for dt in SHIFTS}
            rows.append(Trial(phone, visit, not old, reversal, predictions[phone], reads))
            h = reads[0][0]
            if h is not None:
                residuals[phone] = h - visit.height
        past.append(Past(visit, residuals))
    return rows


def pairs(rows, errors):
    groups = {name: [] for name in ('same_direction', 'opposite_disjoint',
                                     'opposite_shared', 'parallel_phones')}
    for a, b in combinations(rows, 2):
        if a.visit == b.visit and a.phone != b.phone:
            group = 'parallel_phones'
        elif a.phone == b.phone and a.visit.key == b.visit.key:
            if a.visit.sign == b.visit.sign:
                group = 'same_direction'
            elif a.visit.end == b.visit.start:
                group = 'opposite_shared'
            else:
                group = 'opposite_disjoint'
        else:
            continue
        x, y = a.reads[0][0], b.reads[0][0]
        groups[group].append(None if x is None or y is None else abs(x-y))
    def diff(values):
        present = [v for v in values if v is not None]
        return dict(total=len(values), observed=len(present), missing=len(values)-len(present),
                    abs_diff_m=errors(present))
    return {k: diff(v) for k, v in groups.items()}


def metric(items, errors):
    delta = [abs(h-H) for h, H in items]
    return dict(abs_m=errors(delta), within_040=sum(e <= .4 for e in delta),
                within_065=sum(e <= .65 for e in delta),
                height_pass=sum(h >= 1.5 and abs(h-H) <= max(.65, min(1.5, .15*H))
                                for h, H in items))


def score(rows, errors, mode='strict', dt=0):
    raw, corrected = [], []
    won = lost = applied = steady = unknown = 0
    for row in rows:
        h, stable = row.reads[dt]
        if h is None:
            continue
        H = row.visit.height
        b = row.prior[mode]
        applied += int(b is not None)
        x = h - (b or 0.)
        raw.append((h, H))
        corrected.append((x, H))
        gain = abs(h-H) - abs(x-H)
        won += int(gain > 1e-9)
        lost += int(gain < -1e-9)
        steady += int(stable is True)
        unknown += int(stable is None)
    return dict(total=len(rows), observed=len(raw), missing=len(rows)-len(raw),
                first=sum(r.first for r in rows), applied=applied,
                stable=steady, stability_unknown=unknown,
                won=won, lost=lost, tied=len(raw)-won-lost,
                survey=metric(raw, errors), adjusted=metric(corrected, errors))


def supported(summary):
    def better(q):
        a, b = q['survey'], q['adjusted']
        return b['abs_m']['mean'] < a['abs_m']['mean'] and b['height_pass'] >= a['height_pass']
    ready = [q for q in summary.values() if q['observed']]
    return len(ready) == 3 and all(better(q) for q in ready)


def evaluate(rows, phones, errors):
    common = [r for r in rows if all(h is not None for h, _ in r.reads.values())]
    modes = {}
    for mode in MODES:
        active = [r for r in rows if r.prior[mode] is not None]
        modes[mode] = dict(all=score(rows, errors, mode), eligible=score(active, errors, mode))
    by_phone = {p: score([r for r in rows if r.phone == p], errors) for p in phones}
    groups = dict(first=lambda r:r.first, repeat=lambda r:not r.first,
                  up=lambda r:r.visit.sign == 1, down=lambda r:r.visit.sign == -1,
                  shared=lambda r:r.reversal, disjoint=lambda r:not r.reversal,
                  stable=lambda r:r.reads[0][1] is True, unstable=lambda r:r.reads[0][1] is False,
                  no_stability=lambda r:r.reads[0][1] is None)
    return dict(supports_primary=supported(by_phone), pair_diff=pairs(rows, errors),
                conditions=modes, strict_by_device=by_phone,
                strict_subsets={k: score([r for r in rows if f(r)], errors) for k,f in groups.items()},
                end_shift_ms={str(k): dict(all=score(rows, errors, dt=k),
                                          common=score(common, errors, dt=k)) for k in SHIFTS})
