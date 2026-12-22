"""Build a private per-site cache of pseudonymous packets and causal gait estimates."""
import argparse
from pathlib import Path
import numpy as np
from .data import Inputs


def reduce_records(buf, keymap):
    retained=[]
    for raw in buf.splitlines():
        fields=raw.split(b";")
        wifi=fields[0]==b"WIFI"
        try:
            stamp=fields[1]
            db=fields[4+2*wifi]
            key=fields[3+wifi]
            if not key or not -110<float(db)<-10 or not np.isfinite(float(stamp)):
                continue
            ident=keymap.setdefault((wifi,key),str(len(keymap)).encode())
            # Preserve only callback time and pseudonymous signal strength. No
            # names, device addresses, raw keys, broadcast payload or UTC.
            retained.append(b";".join((b"WIFI",stamp,b"",b"",ident,b"",db)
                                     if wifi else (b"BLE4",stamp,b"",ident,db)))
        except (ValueError,IndexError):
            continue
    return b"\n".join(retained)


def prepare(cache,year,archive=None):
    source=Inputs(cache,year,archive)
    keys={}
    for part in ("train","validation"):
        count=0
        for i,radio,t,speed,points in source.records(part):
            payload=reduce_records(radio,keys)
            dest=source.private/f"{part}-{i:03}.npz"
            fields=dict(times=t,speed=speed,rf=np.frombuffer(payload,dtype=np.uint8))
            if points is not None:
                fields["points"]=points
            np.savez_compressed(dest,**fields)
            count+=1
            if count%20==0:
                print(year,part,count,flush=True)
        print(year,part,"done",count,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("--archive25")
    p.add_argument("--years",nargs="+",default=["2020","2022","2025"],choices=("2020","2022","2025"))
    args=p.parse_args()
    for year in args.years:
        prepare(args.cache,year,args.archive25 if year=="2025" else None)
