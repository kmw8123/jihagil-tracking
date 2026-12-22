"""Compute only aggregate validation metrics. No raw identifiers or weights in the report."""
import argparse
import json
from pathlib import Path
import numpy as np
from tracking.evaluate import metrics,evaluate
from tracking.signals import localize
from .data import Inputs,SIZES
from .model import Fingerprint


def cached(source,part):
    slot=("train","validation").index(part)
    for i in range(SIZES[source.year][slot]):
        with np.load(source.private/f"{part}-{i:03}.npz",allow_pickle=False) as row:
            target=row["points"] if part=="train" else None
            yield row["rf"].tobytes(),row["times"],row["speed"],target


def validate(root,year):
    source=Inputs(root,year)
    model=Fingerprint(cached(source,"train"))
    print(year,"fit complete",len(model.sites),"sites",flush=True)
    errors={}
    total=0
    for i,(radio,t,speed,_) in enumerate(cached(source,"validation")):
        if not np.allclose(t,.5*np.arange(1,len(t)+1)):
            raise ValueError("Not a fixed sensor clock")
        simple=localize(radio,t,model.baseline)
        kern,proto,quality=model.likelihood(radio,t,speed)
        results=dict(simple=simple,
                     prototypes=model.decode(20*proto,quality,speed,motion=False),
                     kernel=model.decode(13*kern,quality,speed,motion=False),
                     combined=model.decode(8*kern+10*proto,quality,speed,motion=False),
                     online=model.decode(8*kern+10*proto,quality,speed))
        # All predictions are frozen here. No validation references loaded before this line.
        labels=source.labels_for_scoring(i)
        for key,path in results.items():
            estimate=path[:,:3].copy()
            estimate[path[:,3]<1e-6]=np.nan
            errors.setdefault(key,[]).append(evaluate(t,estimate,labels,source.origin))
        total+=len(t)
        # Private validation replay. No evaluation references in the file.
        np.savez_compressed(source.private/f"pred-{i:03}.npz",t=t,online=results["online"],
                            kernel=kern,proto=proto,quality=quality,simple=simple)
        print(year,i+1,len(t),flush=True)
    report=dict(year=year,training_sessions=SIZES[year][0],validation_sessions=SIZES[year][1],
                training_sites=len(model.sites),ticks=total,
                summary={k:metrics(np.vstack(v)) for k,v in errors.items()})
    print(year,{k:(v["horizontal_5m_pct"],v["joint_pct"]) for k,v in report["summary"].items()},flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache")
    p.add_argument("--years",nargs="+",choices=("2020","2022","2025"),default=["2020","2022","2025"])
    args=p.parse_args()
    for year in args.years:
        stats=validate(args.cache,year)
        dest=Path(__file__).with_name(f"validation{year}.json")
        dest.write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n",encoding="utf8")
