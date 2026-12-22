"""Aggregate spread at repeated training landmarks and receptor callback intervals."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import numpy as np

from .data import Inputs
from .run import cached


def describe(root,year):
    source=Inputs(root,year)
    values=[defaultdict(list),defaultdict(list)]
    intervals=[[],[]]
    for part in ("train","validation"):
        for buf,times,_,locations in cached(source,part):
            events=([],[])
            for line in buf.splitlines():
                fields=line.split(b";")
                w=int(fields[0]==b"WIFI")
                events[w].append((float(fields[1]),fields[3+w],float(fields[4+2*w])))
            for w in (0,1):
                if not events[w]:
                    continue
                if part=="validation":
                    intervals[w].extend(np.diff(np.unique([r[0] for r in events[w]])))
                    continue
                x=sorted(events[w])
                j=0
                last={}
                for stamp,pos in zip(times,locations):
                    while j<len(x) and x[j][0]<=stamp:
                        t,key,db=x[j]
                        last[key]=(t,db)
                        j+=1
                    for key,(t,db) in last.items():
                        if stamp-t<=(3.5,7)[w]:
                            values[w][(*pos,key)].append(db)
    out={}
    for w,name in enumerate(("BLE","WIFI")):
        spread=[np.std(x,ddof=1) for x in values[w].values() if len(x)>=3]
        out[name]={"validation_gap_median_s":round(float(np.median(intervals[w])),4) if intervals[w] else None,
                   "validation_gap_p90_s":round(float(np.percentile(intervals[w],90)),4) if intervals[w] else None,
                   "training_within_point_sd_median_db":round(float(np.median(spread)),2) if spread else None}
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    args=parser.parse_args()
    summary={year:describe(args.cache,year) for year in ("2020","2022","2025")}
    print(json.dumps(summary,indent=2))
    Path(__file__).with_name("dispersion.json").write_text(json.dumps(summary,allow_nan=False,indent=2)+"\n",encoding="utf8")
