"""NIST development only. Compare trailing causal pressure features with later scoring."""
from . import as4 as a
from .ablate import PREFIX,var
import argparse
from pathlib import Path
from .ablate import select
import subprocess
import hashlib
import numpy as np
import json

DT = 250
WINDOWS = (1,2,4)
# A fixed diagnostic bound for deciding the sign, not a fitted decision gate.
CUE = .10
SUPPORT = 3

def pressure(raw,origin):
    pos=0
    t=[]
    p=[]
    while pos<len(raw):
        n=raw[pos]
        pos+=1
        if n>=128:
            start=pos-1
            while raw[pos]&128: pos+=1
            pos+=1
            n=var(raw[start:pos])
        end=pos+n
        match=PREFIX.match(raw,pos,end)
        a.require(match and end<=len(raw),"Unexpected AS4 framing")
        if match[3]==b"\x06":
            ms=var(match[1])-origin
            if ms>=0:
                e=a.sensors._message(raw[pos:end])
                channel=a.sensors._message(e[4],sensor=True)
                values=a.sensors._values(channel[4],(1,3))
                a.require(channel[1]==6 and e[2]-origin==ms and not any(values[1:]), "Unexpected barometer payload")
                t.append(ms)
                p.append(values[0])
        pos=end
    ms=np.asarray(t,np.int64)
    a.require(np.all(np.diff(ms)>=0),"Barometer time inversion")
    return ms,np.asarray(p,float)

def features(stamp,p,through_ms):
    """Observe only packets in the current closed receipt bin and preceding bins."""
    ticks=np.arange(DT,through_ms+1,DT)
    right=np.searchsorted(stamp,ticks,side="right")
    pressure_bin=np.full(len(ticks),np.nan)
    for j,(lo,hi) in enumerate(zip(np.r_[0,right[:-1]],right)):
        samples=p[lo:hi]
        keep=samples[(samples>=250)&(samples<=1150)]
        if len(keep):pressure_bin[j]=np.median(keep)
    out={}
    gaps=np.r_[0,np.cumsum(~np.isfinite(pressure_bin))]
    for w in WINDOWS:
        lag=1000*w//DT
        u=np.full(len(ticks),np.nan)
        if lag<len(ticks):
            ready=gaps[lag+1:]-gaps[:-lag-1]==0
            u[lag:]=np.where(ready,-8434.5*np.log(pressure_bin[lag:]/pressure_bin[:-lag])/w,np.nan)
        out[w]=u
    return ticks,pressure_bin,out

def active(x):return x>=CUE
def first_run(mask):
    if len(mask)<SUPPORT:return None
    hits=np.flatnonzero(np.convolve(mask.astype(int),np.ones(SUPPORT,dtype=int),"valid")==SUPPORT)
    return int(hits[0]+SUPPORT-1) if len(hits) else None

def phase_rows(series,ms,xyz,parts):
    ticks=np.arange(DT,ms[-1]+1,DT)
    current=np.full(len(ticks),np.nan)
    current[:min(len(series),len(ticks))]=series[:len(ticks)]
    out=[]
    for i,j,k in parts:
        mask=(ticks>ms[i])&(ticks<=ms[j])
        v=current[mask]
        t=ticks[mask]
        finite=np.isfinite(v)
        duration=(ms[j]-ms[i])/1000
        gt=xyz[j]-xyz[i]
        sign=np.sign(gt[2]) if k!="landing" else 0
        cue=active(v*sign) if sign else np.abs(v)<CUE
        first=first_run(cue)
        wrong=active(-sign*v) if sign else active(np.abs(v))
        opposite=first_run(wrong)
        # For landings, require the same false direction for all three ticks.
        if not sign:
            ids=[n for n in (first_run(active(v)),first_run(active(-v))) if n is not None]
            opposite=min(ids) if ids else None
        avg=np.nanmean(v) if finite.any() else None
        out.append(dict(kind=k,dt=duration,rise=gt[2]/duration,run=np.linalg.norm(gt[:2])/duration,
                        wrong_first=opposite is not None and (first is None or opposite<first),
                        any_wrong=opposite is not None,n=len(v),available=int(finite.sum()),first_s=(t[first]-ms[i])/1000
                        if first is not None else None,mean_mps=avg,hit=int(np.sum(cue)),
                        wrong=int(np.sum(active(-sign*v))) if sign else int(np.sum(active(abs(v))))))
    return out

def quart(x):
    return a.quant(x) if len(x) else None

def coefficient(x,y):
    if len(x)<3 or np.std(x)<1e-9 or np.std(y)<1e-9:return None
    return round(float(np.corrcoef(x,y)[0,1]),4)

def describe(rows):
    ready=[r for r in rows if r["mean_mps"] is not None]
    delays=[r["first_s"] for r in rows if r["first_s"] is not None]
    truth=np.array([r["rise"] for r in ready])
    obs=np.array([r["mean_mps"] for r in ready])
    return dict(segments=len(rows),valid_segments=len(ready),
                ticks=sum(r["n"] for r in rows),available=sum(r["available"] for r in rows),
                cue_ticks=sum(r["hit"] for r in rows),wrong_ticks=sum(r["wrong"] for r in rows),
                cue_3=len(delays),wrong_3=sum(r["any_wrong"] for r in rows),
                wrong_first=sum(r["wrong_first"] for r in rows),delay_s=quart(delays),
                abs_avg_error_mps=quart(abs(obs-truth)),
                abs_avg_vertical_mps=quart(abs(obs)),bias_mps=quart(obs-truth))

def relationship(rows,raw,full):
    ok=np.array([k for k,r in enumerate(rows) if r["mean_mps"] is not None],int)
    x=np.array([abs(rows[i]["mean_mps"]) for i in ok])
    gt=np.array([rows[i]["run"] for i in ok])
    residual=raw[ok]-gt
    return dict(n=len(ok),reported_abs_rate_vs_true_horizontal=coefficient(x,gt),
                reported_abs_rate_vs_raw_horizontal=coefficient(x,raw[ok]),
                reported_abs_rate_vs_full_horizontal=coefficient(x,full[ok]),
                reported_abs_rate_vs_raw_excess=coefficient(x,residual),
                horizontal_minus_raw_mps=quart(-residual))

def edges(series,ms,parts):
    # Both sides of each known flat landing. No extrapolation before launch or
    # after the last reference mark. Shared intervals are diagnostics only.
    windows={key:[] for key in ("flat_last_1s","up_or_down_first_1s","up_or_down_last_1s","flat_first_1s")}
    for j,(i,k,kind) in enumerate(parts):
        if kind!="landing":continue
        a.require(j>0 and j+1<len(parts) and ms[k]-ms[i]>=1000,"Unexpected landing duration")
        sign=lambda index: 1 if parts[index][2]=="up" else -1
        for label,at,sgn in [("flat_last_1s",ms[k],sign(j+1)),
                             ("up_or_down_first_1s",ms[k]+1000,sign(j+1)),
                             ("up_or_down_last_1s",ms[i],sign(j-1)),
                             ("flat_first_1s",ms[i]+1000,sign(j-1))]:
            end=at//DT
            v=series[end-4:end]*sgn
            a.require(len(v)==4, "Insufficient sensor timeline")
            windows[label].append(v)
    result={}
    for label,observations in windows.items():
        x=np.concatenate(observations)
        result[label]=dict(ticks=len(x),available=int(np.isfinite(x).sum()),
            corresponding_direction=int(active(x).sum()),opposite_direction=int(active(-x).sum()),
            quiet=int((np.abs(x)<CUE).sum()))
    return result

def check():
    # Constant rise and a one-second hole. Closed bins, no stale support.
    ms=np.arange(25,14001,25,dtype=np.int64)
    p=1000*np.exp(-.2*ms/1000/8434.5)
    t,y,rates=features(ms,p,14000)
    alive=(ms<=5000)|(ms>6000)
    _,_,missing=features(ms[alive],p[alive],14000)
    _,_,absent=features(ms[:0],p[:0],14000)
    for w in WINDOWS:
        good=t>w*1000
        np.testing.assert_array_equal(np.isfinite(rates[w]),good)
        np.testing.assert_allclose(rates[w][good],.2,rtol=0,atol=1e-8)
        np.testing.assert_array_equal(np.isfinite(missing[w]),good & ((t<=5000)|(t>6000+1000*w)))
        a.require(np.isnan(absent[w]).all(),"Output from absent barometer")
    for cut in (250,2500,5000,7750,11300):
        x=ms<=cut
        _,_,prefix=features(ms[x],p[x],cut)
        for w in WINDOWS:
            np.testing.assert_array_equal(prefix[w],rates[w][t<=cut])
    a.require(first_run(np.array([False,True,True,True]))==3,"Premature cue")

def data(z,entry,weights,baseline,previous):
    member=entry.filename.replace("_Sensors_","_Dots_")
    with z.open(member) as f:launch=next(a.dot_reader(f))[1]
    record=z.read(entry)
    stamp,p=pressure(record,launch)
    inertial,counts=select(record,launch)
    a.require(counts==baseline["samples"],"Inertial stream differs")
    limit=int(a.PACK.unpack_from(inertial,len(inertial)-a.PACK.size)[0])
    ticks,bins,rates=features(stamp,p,limit)
    # For missing-data stress only, remove each second at 15-16s in 30s cycles.
    keep=(stamp%30000<=15000)|(stamp%30000>16000)
    _,_,holes=features(stamp[keep],p[keep],limit)
    for cut in (3000,30999,188250):
        got=stamp<=cut
        _,_,early=features(stamp[got],p[got],cut)
        for w in WINDOWS:np.testing.assert_array_equal(early[w],rates[w][ticks<=cut])
    result=subprocess.run(["node","--single-threaded",str(a.HERE/"ablate.mjs"),str(weights)],
                          input=inertial,stdout=subprocess.PIPE,check=True)
    replay=json.loads(result.stdout)
    # From here on, scores use reference data. No feedback to the estimator.
    base=a.score(z,member,launch,replay["full"])
    a.require(all(base[k]==baseline[k] for k in base),"Baseline differs")
    with z.open(member) as f:ms=np.array(list(a.dot_reader(f)))[:,1]-launch
    table=list(a.csv.reader(a.StringIO(z.read(a.INDEX).decode("utf-8-sig"))))[1:]
    xyz=np.array([r[-3:] for r in table],float)
    parts=a.groups(xyz)
    flights=[r for r in parts if r[2]!="landing"]
    a.require(ms[-1]<=limit and len(flights)==48 and len(parts)==86,"Scoring timeline")
    durations,ref,truth=[],[],[]
    for i,j,k in flights:
        sec=(ms[j]-ms[i])/1000
        d=xyz[j]-xyz[i]
        durations.append(sec)
        ref.append(np.linalg.norm(d[:2])/sec)
        truth.append(abs(d[2])/sec)
    speed={}
    for key in ("raw","full"):
        length=np.array([v["distance"] for v in a.intervals(xyz,ms,replay[key],flights)])
        a.require(round(float(length.sum()),5)==previous["length"][key]["sum_m"],"Horizontal total")
        speed[key]=length/np.array(durations)
    in_eval=(stamp<=ms[-1])
    timing=dict(samples=int(in_eval.sum()),rejected=int((in_eval&((p<250)|(p>1150))).sum()),
                tick_count=int(ms[-1]//DT),valid_bins=int(np.isfinite(bins[ticks<=ms[-1]]).sum()),
                pressure_interval_ms=quart(np.diff(stamp[in_eval])))
    horizontal=dict(reference_mps=quart(ref),reference_absolute_vertical_mps=quart(truth),
                    raw_mps=quart(speed["raw"]),full_mps=quart(speed["full"]),
                    true_vertical_vs_horizontal=coefficient(truth,ref),
                    true_horizontal_vs_raw=coefficient(ref,speed["raw"]))
    by_lag={}
    for lag in WINDOWS:
        samples=phase_rows(rates[lag],ms,xyz,parts)
        stairs=[r for r in samples if r["kind"]!="landing"]
        flat=[r for r in samples if r["kind"]=="landing"]
        out=dict(flights=describe(stairs),landings=describe(flat),
                 relationship=relationship(stairs,speed["raw"],speed["full"]),
                 edges=edges(rates[lag],ms,parts))
        for key in ("up","down"):
            sub=[r for r in stairs if r["kind"]==key]
            mask=np.array([r["kind"]==key for r in stairs])
            out[key]=dict(stats=describe(sub),relationship=relationship(sub,speed["raw"][mask],speed["full"][mask]))
        affected=phase_rows(holes[lag],ms,xyz,parts)
        aa=[r for r in affected if r["kind"]!="landing"]
        out["synthetic_gaps"]=dict(flights=describe(aa),landings=describe([r for r in affected if r["kind"]=="landing"]))
        a.require(out["flights"]["ticks"]+out["landings"]["ticks"]==timing["tick_count"],"Coverage")
        by_lag[str(lag)]=out
    return dict(timing=timing,horizontal=horizontal,lag_seconds=by_lag)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pace",type=Path)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    check()
    source=json.loads((a.HERE/"summary.json").read_text("utf8"))
    prior=json.loads((a.HERE/"ablate.json").read_text("utf8"))
    a.require(hashlib.sha256(args.pace.read_bytes()).hexdigest()==source["weights_sha256"]==prior["weights_sha256"],
              "Wrong model")
    a.require(all(a.digest(a.ROOT/p)==d for p,d in source["source_sha256_lf"].items()),"AS4 code changed")
    a.require(all(a.digest(a.HERE/p)==d for p,d in prior["source_sha256_lf"].items()),"Ablation changed")
    report={k:source[k] for k in ("source","people","walks","field_verified","independent_test",
                                  "archive_sha256","weights_sha256")}
    report["settings"]=dict(bin_ms=DT,window_s=list(WINDOWS),cue_mps=CUE,consecutive_ticks=SUPPORT,
                            quantiles=[.25,.50,.75],flat_corridor_available=False)
    report["source_sha256_lf"]={name:a.digest(a.HERE/name) for name in ("height_rate.py","summary.json","ablate.json")}
    report["devices"]={}
    with a.reference.archive(offline=True) as z:
        for (task,model),entry in sorted(a.index(z).items()):
            if task!="AS4":continue
            item=data(z,entry,args.pace,source["devices"][model],prior["devices"][model])
            report["devices"][model]=item
            print(model,item["timing"],flush=True)
            for key,g in item["lag_seconds"].items():
                print(key,g["flights"]["cue_3"],g["flights"]["delay_s"],
                      g["landings"]["wrong_3"],g["relationship"]["reported_abs_rate_vs_true_horizontal"],flush=True)
    a.require(len(report["devices"])==4,"Expected four devices")
    p=a.HERE/"height_rate.json"
    if args.save:
        a.require(not p.is_symlink(),"Unexpected output link")
        p.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n","utf8")
    else:a.require(json.loads(p.read_text("utf8"))==report,"Aggregate changed")

if __name__=="__main__":
    main()
