"""Aggregate the two frozen GNSS arms without fitting or touching private caches."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
import numpy as np
from motion_bank.prepare import cache, load, VAL, HERE
from signal_match.baseline import path
from signal_match.train import source
from tracking.train import xy
from tracking.evaluate import evaluate
from recovery.refresh import deduplicate

MODES = dict(plain="field", prior="combined")


def used(t, gps):
    """Candidate rows after deduplication, rank gate and PF gate respectively."""
    eligible = (gps[:, 3]<=50.) & (gps[:, 3]>0.) & np.isfinite(gps).all(1)
    times = t[t.searchsorted(gps[:,0])]
    pf = np.zeros(len(times), bool)
    last = -np.inf
    for i in np.flatnonzero(eligible):
        if times[i]-last >= 3.:
            pf[i] = True
            last = times[i]
    return eligible, pf


def recent(t, q, truth, gpst, gpsxy, r):
    """Last eligible report by the actual inference tick. No later GNSS admitted."""
    out = np.full((len(q),3),np.inf)
    if len(gpst):
        j = np.searchsorted(t,q,side="right")-1
        k = np.searchsorted(gpst,t[j],side="right")-1
        ok = (j>=0)&(k>=0)
        ix = k[ok]
        out[ok] = np.c_[q[ok]-gpst[ix],np.linalg.norm(gpsxy[ix]-truth[ok],axis=1),r[ix]]
    return out


def session(year,i):
    job = (year,"validation",i)
    a = load(path(job))
    b = load(cache(*job,kind="modes"))
    for k in ("t","start","ref","origin","v","pressure"):
        np.testing.assert_array_equal(a[k],b[k])
    t = a["t"]
    with np.load(source(job),allow_pickle=False) as src:
        raw = src["GNSS"]
    gps = deduplicate(raw,t,a["start"][0])
    assert len(gps)==b["removed"].item()
    eligible,pf = used(t,gps)
    assert not np.any(pf & ~eligible)
    x = xy(gps, a["origin"])
    same = np.r_[False, np.linalg.norm(np.diff(x,axis=0),axis=1)<.1][:len(gps)]
    jumps = np.r_[False, np.linalg.norm(np.diff(x,axis=0),axis=1)>20.][:len(gps)]
    packets = dict(radius=gps[:,3], eligible=eligible, particle=pf, repeated=same, jump20=jumps)
    for mode in MODES:
        np.testing.assert_array_equal(a[mode][:,2],b[mode][:,2])
        if not eligible.any():
            np.testing.assert_array_equal(a[mode],b[mode])
    # Only scoring and cohort labels below. The two predictions are immutable.
    with np.load(source(job),allow_pickle=False) as src:
        y=src["POSI"]
    np.testing.assert_array_equal(y[0],a["start"])
    q = y[1:,0]
    truth = xy(y[1:],a["origin"])
    proximity = recent(t,q,truth,gps[eligible,0],x[eligible],gps[eligible,3])
    p = dict(age=proximity[:,0],error=proximity[:,1],radius=proximity[:,2])
    for mode in MODES:
        for arm,d in (("normal",a),("masked",b)):
            e = evaluate(t,d[mode],y,d["origin"])
            p[mode+"_"+arm] = e[:,0]
            p[mode+"_"+arm+"_ok"] = (e[:,0]<=5.) & (e[:,1]==1)
    return packets,p


def count(a):
    return int(np.count_nonzero(a))


def dist(v):
    if not len(v):
        return {"n":0}
    return dict(n=len(v),p50_m=round(float(np.median(v)),2),
                p90_m=round(float(np.percentile(v,90)),2),
                above_5=count(v>5.), above_20=count(v>20.), above_50=count(v>50.))


def combine(rows):
    def cat(k):
        return {key:np.concatenate([r[k][key] for r in rows]) for key in rows[0][k]}
    gps,p = cat(0),cat(1)
    ok = gps["eligible"]
    near = p["age"]<=1.
    good = near & (p["error"]<=5.)
    bad = near & (p["error"]>20.)
    result = dict(sessions=len(rows),with_eligible=sum(bool(r[0]["eligible"].any()) for r in rows),
                  reported_radius=dist(gps["radius"]),eligible=count(ok),pf=count(gps["particle"]),
                  adjacent_under_10cm=count(gps["repeated"]&ok),adjacent_over_20m=count(gps["jump20"]&ok))
    groups = dict(all=np.ones(len(near),bool),reported_within_1s=near,within_1s_error_le5=good,
                  within_1s_error_gt20=bad,older_than_1s=~near,
                  no_fix_yet=~np.isfinite(p["age"]),within_1s_radius_le10=near&(p["radius"]<=10.))
    result["quality"] = {}
    for k,z in groups.items():
        if not k.startswith(("reported_within","within_1s_radius")):continue
        err, rad = p["error"][z],p["radius"][z]
        result["quality"][k] = dict(error=dist(err),reported=dist(rad),
                                    exceeds_reported=count(err>rad),above_twice_reported=count(err>2*rad))
    for mode in MODES:
        a,b = p[mode+"_normal_ok"],p[mode+"_masked_ok"]
        r,s = p[mode+"_normal"],p[mode+"_masked"]
        by = [count(v[mode+"_masked_ok"])-count(v[mode+"_normal_ok"]) for _,v in rows]
        result[mode] = dict(normal_error=dist(r),masked_error=dist(s),
            improved_sessions=sum(c>0 for c in by),worse_sessions=sum(c<0 for c in by),
            max_gain=max(by),max_loss=min(by),gain_from_over20=count(~a&b&(r>20.)),
            loss_to_over20=count(a&~b&(s>20.)),gain_from_over10=count(~a&b&(r>10.)),
            loss_to_over10=count(a&~b&(s>10.)),groups={})
        for k,z in groups.items():
            result[mode]["groups"][k] = dict(n=count(z),normal=count(a&z),masked=count(b&z),
                                        gained=count(~a&b&z),lost=count(a&~b&z))
    return result


def run():
    audit = json.loads((HERE/"outage.json").read_text("utf8"))
    samples = {year:[session(year,i) for i in range(n)] for year,n in VAL.items()}
    samples["all"] = sum(samples.values(),[])
    report = {k:combine(rows) for k,rows in samples.items()}
    for year,d in report.items():
        for key,mode in MODES.items():
            expected = audit[mode][year]
            actual = d[key]["groups"]["all"]
            score = expected["scores"]["prior"]
            assert expected["removed_updates"]==d["reported_radius"]["n"]
            for name,field in (("n","references"),("normal","with_original_gps"),("masked","joint"),
                               ("gained","gained_after_mask"),("lost","lost_after_mask")):
                assert actual[name]==score[field], (key,year,name)
    return report


if __name__=="__main__":
    report = run()
    file = Path(__file__).with_name("summary.json")
    if file.exists():
        if json.loads(file.read_text("utf8"))!=report:raise ValueError("Result changed")
    else:
        with file.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(report["all"])
