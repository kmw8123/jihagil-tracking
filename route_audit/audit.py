"""Read train-derived support and validation only. Store aggregate diagnostics only."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from heading_drift.compare import paths
from heading_drift.model import variants
from heading_drift.run import inputs, data18, files, slots, evaluate, xy

HERE = Path(__file__).resolve().parent
YEARS = ("2018", "2019", "2020", "2022", "2025")
METHODS = ("base", "direct", "trained")


def floors(g):
    h = g.get("heights", g["levels"]*g["height"])
    return {level: cKDTree(g["xyz"][abs(g["xyz"][:, 2]-height) <= 1.8, :2])
            for level, height in zip(g["levels"], h, strict=True)}


def rays(tree, center, radius):
    # Largest number of rays separated by 50 degrees on a fixed-width annulus.
    # Try each circular start; earliest admissible next point maximizes count.
    pts = tree.data[tree.query_ball_point(center, radius + .8)] - center
    pts = pts[np.linalg.norm(pts, axis=1) >= radius - .8]
    angles = np.sort(np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0])))
    best = 0
    for origin in angles:
        offsets = np.sort((angles-origin) % 360)
        n, last = 1, 0.
        for a in offsets:
            if last + 50 <= a <= 310:
                n += 1
                last = a
        best = max(best, n)
    return best


def chord_support(tree, start, end):
    """Support beneath the straight chord, not evidence of the actual walked line."""
    length = np.linalg.norm(end-start)
    if length < 5:
        return None, None
    uv = (end-start)/length
    line = np.linspace(start, end, int(np.ceil(length*2))+1)
    gap = tree.query(line)[0].max()
    # Require separated lateral bands at all three stations along a chord.
    # Each cross-section must also have near-centre support.
    lateral = []
    for f in (.25, .5, .75):
        center = start + f*(end-start)
        z = tree.data[tree.query_ball_point(center, 10.)] - center
        side = z[abs(z@uv) <= .85] @ np.array([-uv[1], uv[0]])
        if not len(side) or min(abs(side)) > 1.5:
            return float(gap), None
        bands = np.split(np.sort(side), np.where(np.diff(np.sort(side)) > 1.8)[0]+1)
        lateral.append([float(np.median(b)) for b in bands if min(abs(b)) >= 2.5])
    return float(gap), any(max(x, y, z)-min(x, y, z) <= 1.5
                           for x in lateral[0] for y in lateral[1] for z in lateral[2])


def segments(state, t, y):
    idx = np.searchsorted(t, y[:, 0], side="right")
    length = state["old"]*.5
    v = length*state["gyro"]*np.exp(1j*np.angle(state["az"]))
    def sums(x):
        return np.diff(np.cumsum(np.r_[0, x])[idx])
    return sums(v), sums(length), sums(state["valid"]) == np.diff(idx)


def split_error(z, pred):
    r, p = abs(z), abs(pred)
    angle = abs(np.angle(pred/z))
    radial = abs(p-r)
    bearing = 2*np.sqrt(r*p)*np.sin(.5*angle)
    if not np.isclose(radial**2+bearing**2, abs(z-pred)**2):
        raise ValueError("Displacement decomposition failed")
    return (np.rad2deg(angle), p/r, radial, bearing, abs(z-pred))


def audit(job, stream):
    year, part, _ = job
    if part != "validation" or year not in YEARS:
        raise ValueError("Validation only")
    g, links, o, d, start, a = inputs(job)
    # The inference code receives only training geometry, the known start and sensors.
    p = paths(o, d, start, a, g, links)
    states = variants(o, d, a)[0]
    t = d["t"]
    y = data18()[1][job[2]][1]["POSI"] if year == "2018" else np.load(files(job)[1], allow_pickle=False)
    if not np.array_equal(y[0], start) or np.any(np.diff(y[:, 0]) <= 0):
        raise ValueError("Checkpoints inconsistent")
    dt = np.diff(y[:, 0])
    m = xy(y, g["origin"])
    z = np.diff(m[:, 0]+1j*m[:, 1])
    changed = np.diff(y[:, 3]) != 0
    ix = t.searchsorted(y[1:, 0], side="right") - 1
    if np.any(ix < 0) or np.any(y[1:, 0] - t[ix] > .501):
        raise ValueError("No fresh estimate. Update diagnostics to retain missing pairs.")
    e = {k: evaluate(t, p[k], y, g["origin"]) for k in METHODS}
    if any(not np.isfinite(r[:, 0]).all() for r in e.values()):
        raise ValueError("Missing prediction. Do not report a reduced denominator.")
    est = p["trained"][ix, :2]
    delta = np.diff(np.vstack([m[0], est]), axis=0) - np.diff(m, axis=0)
    localized = np.linalg.norm(delta, axis=1)
    prior = np.r_[0., e["trained"][:-1, 0]]
    raw = {k: segments(states[k], t, y) for k in ("base", "direct")}
    trees = floors(g)
    latest = -np.inf
    rows = []
    for i in range(len(z)):
        level = y[i+1, 3]
        ref, tree = m[i+1], trees[level]
        nearest = tree.query(ref)[0]
        if not np.isfinite(nearest):
            raise ValueError("Map lacks a whole level")
        local = nearest <= 1.
        length_ok = not changed[i] and abs(z[i]) >= 5
        if changed[i]:
            latest = y[i+1, 0]
        age = y[i+1, 0] - latest
        angle = None
        if i and length_ok and not changed[i-1] and abs(z[i-1]) >= 5:
            angle = abs(np.angle(z[i]/z[i-1], deg=True))
        straight = angle is not None and angle <= 15
        turn = angle is not None and angle >= 45
        mult = local and rays(tree, ref, 6.) >= 3
        wide = local and rays(tree, ref, 8.) >= 3
        gap, parallel = chord_support(tree, m[i], ref) if length_ok else (None, None)
        estimates = {}
        if length_ok:
            for k, (v, speed, usable) in raw.items():
                if usable[i] and abs(v[i]) > .01:
                    estimates[k] = (*split_error(z[i], v[i]), abs(speed[i]-abs(z[i]))/dt[i])
        late = y[i+1, 0] - start[0] > 60.
        tags = dict(all=True, first60=not late, late=late, switch=changed[i],
                    stable=not changed[i], first_same_after_switch=bool(i and changed[i-1] and not changed[i]),
                    after_switch_30s=0 < age <= 30., before_switch=age == np.inf,
                    since_switch_30s_plus=30 < age < np.inf, near=local, gap_gt5=nearest>5.,
                    rays3=mult, rays_under3=local and not mult, wide3=wide, wide_under3=local and not wide,
                    same_ge5=length_ok, turn=turn, straight=straight,
                    chord_gap_gt2=gap is not None and gap>2.,
                    chord_gap_gt5=gap is not None and gap>5.,
                    chord_within2=gap is not None and gap<=2.,
                    parallel=parallel is True, no_parallel=parallel is False,
                    turn_late=turn and late, straight_late=straight and late,
                    prior_ok=prior[i]<=5., prior_far=prior[i]>5.,
                    wrong_xy=e["trained"][i, 0]>5., near_wrong=local and e["trained"][i, 0]>5.)
        row = dict(stream=stream, tags={k for k,v in tags.items() if v},
                   errors={k:(float(e[k][i, 0]), bool(e[k][i, 1])) for k in METHODS},
                   local_error=float(localized[i]), previous=float(prior[i]), estimates=estimates,
                   predicted_support=float(tree.query(est[i])[0]), coverage=float(nearest),
                   length=float(abs(z[i])), dt=float(dt[i]))
        rows.append(row)
    return rows


def med(v):
    return round(float(np.median(v)), 3)


def count(mask):
    return int(np.sum(mask))


def summarize(rows):
    out = dict(n=len(rows), records=len(set(r["stream"] for r in rows)))
    for k in METHODS:
        err, floor = np.array([r["errors"][k] for r in rows]).T
        out[k] = dict(xy5=count(err<=5), joint5=count((err<=5)&(floor==1)),
                      joint3=count((err<=3)&(floor==1)), median_m=med(err),
                      p90_m=round(float(np.percentile(err,90)),3))
    err, floor = np.array([r["errors"]["trained"] for r in rows]).T
    coverage = np.array([r["coverage"] for r in rows])
    prev = np.array([r["previous"] for r in rows])
    support = np.array([r["predicted_support"] for r in rows])
    local = np.array([r["local_error"] for r in rows])
    fail = err > 5
    out.update(length_m=med([r["length"] for r in rows]), duration_s=med([r["dt"] for r in rows]),
               within1=count(coverage<=1.), xy_fail=count(fail), prior_far=count(prev>5),
               local_error_m=med(local), local_over5=count(local>5),
               fail_with_prior_far=count(fail&(prev>5)),
               fail_despite_small_local_error=count(fail&(local<=5)),
               fail_with_prior_far_and_small_local_error=count(fail&(local<=5)&(prev>5)),
               fail_from_good_prior=count(fail&(prev<=5)),
               fail_both_supported=count(fail&(floor==1)&(coverage<=1)&(support<=2.)))
    for method in ("base", "direct"):
        use = [r["estimates"][method] for r in rows if method in r["estimates"]]
        if not use:
            continue
        angle, ratio, radial, bearing, diag, speed = np.array(use).T
        out[method+"_raw"] = dict(n=len(use), angle_deg=med(angle), ratio=med(ratio),
            radial_m=med(radial), bearing_m=med(bearing), error_m=med(diag),
            error_over5=count(diag>5), bearing_larger=count(bearing>radial),
            bearing_larger_when_over5=count((diag>5)&(bearing>radial)),
            radial_over5=count(radial>5.), bearing_over5=count(bearing>5.),
            speed_to_chord_mae_mps=round(float(speed.mean()),3))
    return out


def contrast(rows, positive, negative):
    # Compare within the same recording to reduce route and device confounding.
    rates = defaultdict(lambda:[[], []])
    for r in rows:
        for i, key in enumerate((positive,negative)):
            if key in r["tags"]:
                rates[r["stream"]][i].append(r["errors"]["trained"][0]>5)
    diff = np.array([np.mean(a)-np.mean(b) for a,b in rates.values() if a and b])
    if not len(diff):
        return {"records": 0}
    return dict(records=len(diff), mean_difference_pp=round(float(diff.mean()*100),2),
                worse=count(diff>0), better=count(diff<0), tied=count(diff==0))


def stats(rows):
    labels = sorted(set.union(*(r["tags"] for r in rows)))
    groups = {tag:summarize([r for r in rows if tag in r["tags"]]) for tag in labels}
    pairs = [("turn", "straight"), ("late","first60"), ("after_switch_30s","before_switch"),
             ("rays3","rays_under3"), ("wide3","wide_under3"), ("parallel","no_parallel"),
             ("chord_gap_gt2","chord_within2")]
    groups["paired"] = {a+"_minus_"+b: contrast(rows,a,b) for a,b in pairs}
    return groups


def run():
    ref = json.loads((HERE.parent/"heading_drift/rank_validation.json").read_text(encoding="utf8"))
    jobs = [("2018", "validation", i) for i in range(15)] + list(slots("validation"))
    out = {}
    pooled = []
    for year in ("2025", "2018", "2019", "2020", "2022"):
        rows = []
        for i, job in enumerate(jobs):
            if job[0] == year:
                rows.extend(audit(job, i))
        out[year] = stats(rows)
        q = out[year]["all"]
        for k in METHODS:
            for field, key in (("xy_count","xy5"),("pass5","joint5"),("pass3","joint3")):
                if q[k][key] != ref[year]["all"][k][field]:
                    raise ValueError("Unassisted reference changed")
        print(year, len(rows), q["trained"], q["fail_both_supported"], q["direct_raw"], flush=True)
        pooled.extend(rows)
    if len(pooled) != 691 or len(jobs) != 63:
        raise ValueError("Unexpected validation cohort")
    out["pooled"] = stats(pooled)
    print("pooled", out["pooled"]["all"], out["pooled"]["paired"], flush=True)
    return out


if __name__ == "__main__":
    report = run()
    HERE.joinpath("results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                             encoding="utf8", newline="\n")
