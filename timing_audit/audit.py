"""Replay the frozen correction on public validation only. No tracking cache writes."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.spatial import cKDTree

from signal_match.extract import HERE, YEARS, records, target, ipin2018
from signal_match.train import geo, VAL, source, xy
from signal_match.score import load, path, known, seq, undirected
from signal_match.features import build, wifi, bluetooth
from signal_match.align import likelihood
from signal_match.confidence import alternatives
from tracking.evaluate import evaluate
from tracking.motion import at
from .measure import elapsed, brackets, counts, success, summary


def original(year):
    if year != "2018":
        # Existing extractor verifies the development ID and SHA for these four archives.
        yield from records(year, "validation")
        return
    # No implicit downloads. Read only the allow-listed validation members.
    file = ipin2018.ROOT / (ipin2018.PACKAGE + ".zip")
    prefix = ipin2018.BASE + ipin2018.FOLDERS["validation"]
    with ZipFile(file) as z:
        names = sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith(".txt"))
        if len(names) != VAL[year] or len(set(names)) != len(names):
            raise ValueError("Unrecognized public archive")
        for i, name in enumerate(names):
            yield i, z.read(name)


def fixes(t, d, imu, aux, feat, greedy):
    """Count available channels, dropped estimates and changed XY on the full grid."""
    q = t[:, None] - np.arange(24, -1, -1)/50.
    active = ((elapsed(imu["ACCE"][:, 0], q) <= .16)
              & (elapsed(imu["GYRO"][:, 0], q) <= .16)).mean(axis=1) > .7
    mag = feat["field"][1]
    radio = wifi(t, aux["WIFI"], aux["MAGN"])[1] | (bluetooth(t, aux["BLE4"])[:, -1] > 0)
    ok = feat["combined"][1]
    prev = np.isfinite(d["prior"]).all(1)
    curr = np.isfinite(greedy).all(1)
    changed = prev & curr & (np.linalg.norm(greedy[:, :2]-d["prior"][:, :2], axis=1) > .001)
    age = elapsed(t[ok], t)
    masks = dict(no_imu=~active, no_mag=~mag, no_radio=~radio,
                 no_aux=~ok, no_aux_over_8s=age > 8.,
                 no_gps_3s=elapsed(imu["GNSS"][:, 0], t) > 3.,
                 no_pressure_3s=elapsed(imu["PRES"][:, 0], t) > 3.,
                 missing_prior=~prev, missing_greedy=~curr, changed=changed,
                 changed_while_no_aux=changed & ~ok,
                 changed_while_no_aux_over_8s=changed & (age > 8.),
                 finite_while_no_imu=~active & curr, invented_after_missing_prior=~prev & curr)
    return Counter(dict(ticks=len(t), **{k:int(v.sum()) for k,v in masks.items()})), masks


def wifi_timing(aux):
    w = aux["WIFI"]
    last, ok = at(aux["MAGN"][:, :2], w[:, 0], 1.)
    delta = last[:, 0]-w[:, 1]
    known_clock = ok & (w[:, 1] > 0.) & (delta >= -.5)
    return Counter(wifi_rows=len(w), wifi_unknown_age=int((~known_clock).sum()),
                   wifi_age_over_10s=int((known_clock & (delta > 10.)).sum()))


def session(job, blob, terrain, models, gate):
    year = job[0]
    with np.load(path(job), allow_pickle=False) as f:
        d = dict(f)
    with np.load(source(job), allow_pickle=False) as f:
        imu = {k:f[k] for k in ("ACCE", "GYRO", "GNSS", "PRES")}
    with np.load(target(job), allow_pickle=False) as f:
        aux = dict(f)
    t = d["t"]
    np.testing.assert_allclose(t, d["start"][0]+.5*np.arange(1, len(t)+1), rtol=0., atol=1e-9)
    # Exactly the frozen greedy prediction. No labels or requested scoring times yet.
    feat = build(t, imu["ACCE"], aux)
    points, p = likelihood(models["combined"], feat["combined"])
    pred = alternatives(d, points, p, gate)["greedy"]
    tick_counts, masks = fixes(t, d, imu, aux, feat, pred)
    tick_counts.update(wifi_timing(aux))
    with np.load(source(job), allow_pickle=False) as f:
        y = f["POSI"]
    np.testing.assert_array_equal(y[0], d["start"])
    q = y[1:, 0]
    j = t.searchsorted(q, side="right")-1
    if np.any(j < 0) or np.any(q-t[j] > .501):
        raise ValueError("This diagnostic needs a separate missing-clock stratum")
    tick = t[j]
    left, right, earlier, tied, used = brackets(blob, y[:, 0], tick).T
    truth = xy(y, d["origin"])
    dist = np.linalg.norm(np.diff(truth, axis=0), axis=1)
    gap = np.diff(y[:, 0])
    grid_dist = np.array([terrain[f].query(pt)[0] if f in terrain else np.inf
                          for f,pt in zip(y[1:,3], truth[1:], strict=True)])
    keys = seq(y)
    train, edges, _ = known(year)
    fields = dict(reference_interval=gap, tick_age=q-tick, previous_imu=left, next_imu=right,
                  accel_age=elapsed(imu["ACCE"][:, 0], q), gyro_age=elapsed(imu["GYRO"][:, 0], q),
                  straight_lower_speed=dist/gap, app_order_reversed=earlier.astype(bool),
                  after_same_timestamp=tied.astype(bool), post_entry_by_tick=used.astype(bool),
                  ordered_imu=(left>=0) & (right>=0) & np.isfinite(left+right),
                  bracket_50ms=(left>=0) & (right>=0) & (left<=.05) & (right<=.05),
                  grid_over_1m=grid_dist>1., grid_over_5m=grid_dist>5.,
                  unknown_point=np.array([k not in train for k in keys[1:]]),
                  novel_edge=np.array([undirected(k) not in edges for k in zip(keys,keys[1:])]),
                  same_point=dist<.1, level_change=np.diff(y[:, 3])!=0,
                  interval_gt30=gap>30., interval_gt60=gap>60., lower_speed_gt3=dist>3.*gap,
                  age_ge_quarter=q-tick>=.25)
    fields.update({k:v[j] for k,v in masks.items()})
    for k, v in (("prior", d["prior"]), ("greedy", pred)):
        err = evaluate(t, v, y, d["origin"])
        fields[k] = (err[:, 0] <= 5.) & (err[:, 1] == 1)
        fields[k+"_3"] = (err[:, 0] <= 3.) & (err[:, 1] == 1)
        fields[k+"_edge"] = np.abs(err[:, 0]-5.) <= .5
        for delay in (0., .5, 1., 2.):
            passed = success(t, v, q-delay, truth[1:], y[1:,3])
            if not delay:
                np.testing.assert_array_equal(passed, fields[k])
            else:
                fields[k+"_delay_"+str(delay)] = passed
    # Only evaluate the estimation interval from departure to the final marker.
    tick_counts["ticks_by_last_label"] = int((t<=q[-1]).sum())
    tick_counts["session_duration_ms"] = int(round((q[-1]-y[0,0])*1000))
    return tick_counts, fields, (year, undirected(keys))


def aggregate(rows):
    ctr, routes = Counter(), defaultdict(int)
    for ticks, fields, route in rows:
        ctr.update(ticks)
        routes[route] += int(fields["greedy"].sum())-int(fields["prior"].sum())
    f = {k:np.concatenate([r[1][k] for r in rows]) for k in rows[0][1]}
    a, b = f["prior"], f["greedy"]
    fmt = lambda mask: counts(a[mask], b[mask])
    effect = np.asarray(list(routes.values()))
    out = dict(records=len(rows), routes=len(routes), routes_improved=int((effect>0).sum()),
               routes_unchanged=int((effect==0).sum()), routes_worse=int((effect<0).sum()),
               ticks=dict(ctr), all=counts(a,b), at_3m=counts(f["prior_3"],f["greedy_3"]),
               stats={k:summary(v) for k,v in f.items() if v.dtype.kind=="f"},
               groups={k:fmt(v) for k,v in f.items() if v.dtype==bool
                       and not k.startswith(("prior","greedy"))})
    out["long_intervals_fraction_of_time"] = round(float(f["reference_interval"][f["interval_gt30"]].sum()
                                                   /f["reference_interval"].sum()),5)
    for key in ("prior","greedy"):
        out[key+"_within_half_m_of_5m"] = int(f[key+"_edge"].sum())
    out["latency"] = {}
    for delay in (.5,1.,2.):
        aa,bb = [f[k+"_delay_"+str(delay)] for k in ("prior","greedy")]
        out["latency"][str(delay)] = dict(**counts(aa,bb),
                 prior_flips=int((aa!=a).sum()), greedy_flips=int((bb!=b).sum()))
    return out


def run():
    fixed = json.loads((HERE/"followup.json").read_text("utf8"))
    with np.load(HERE/"gate.npz", allow_pickle=False) as f:
        gate = dict(f)
    releases = ["gate.npz", "followup.json"] + [f"ipin{y}_combined.npz" for y in YEARS]
    info = {"sha256":{k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in releases}}
    rows = []
    for year in YEARS:
        models = load(year)
        g,_ = geo(year)
        heights = g.get("heights", g["levels"]*g["height"])
        terrain = {level:cKDTree(g["xyz"][abs(g["xyz"][:,2]-h)<=1.8,:2])
                   for level,h in zip(g["levels"], heights, strict=True)}
        sessions = [session((year,"validation",i),blob,terrain,models,gate)
                    for i,blob in original(year)]
        if len(sessions)!=VAL[year]:
            raise ValueError("The development split is incomplete")
        info[year] = aggregate(sessions)
        rows.extend(sessions)
        print(year, info[year]["all"], flush=True)
    info["all"] = aggregate(rows)
    for k in (*YEARS,"all"):
        for label, field in (("all","pass5"),("at_3m","pass3")):
            for model in ("prior","greedy"):
                if info[k][label][model] != fixed[k]["all"][model][field]:
                    raise ValueError("Mismatch against the frozen comparison")
        for key, field in (("gained","gain"),("lost","loss"),("n","references")):
            if info[k]["all"][key] != fixed[k]["all"]["greedy"][field]:
                raise ValueError("Mismatch against frozen counts")
    return info


if __name__=="__main__":
    report = run()
    dest = Path(__file__).with_name("summary.json")
    if dest.exists():
        if json.loads(dest.read_text("utf8")) != report:
            raise ValueError("Local result differs from retained stats")
    else:
        with dest.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(report, allow_nan=False, indent=2)+"\n")
    print(report["all"]["all"])
