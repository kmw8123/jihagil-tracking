"""One physical event per subject/activity/trial. Existing split stays unchanged."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HISTORY = Path(os.getenv("JIHAGIL_RESEARCH", ROOT.parent/"station-guide/research"))
CACHE = Path(os.getenv("JIHAGIL_DATA", HISTORY/"tracking-95-cache")).resolve()/"vertical_modes"
if ROOT in CACHE.parents:
    raise ValueError("Use a private cache outside the repository")
CACHE.mkdir(exist_ok=True,parents=True)
DISC = HISTORY/"2026-12-03/vertical-generalization/data-discovery"
ARCHIVE = Path(os.getenv("JIHAGIL_AICOS", DISC/"AICOS-HAR-v1.0.1.zip"))
OFFICIAL = "ace7708f0805638735162ad5b0471d5c3018f2468db79f7995618907510517f3"
ADVIO = HISTORY/"2026-12-02/phone-motion-fusion-validation/data-discovery"
REFERENCE = HISTORY/"2026-12-03/vertical-event-validation/event-results.json"
SEED = "vertical-generalization-20261203-v1"
SPLITS = ("train","validation","final")
LABELS = ("other","stairs_up","stairs_down","elevator_up","elevator_down","escalator_up","escalator_down")
CODES = {"Upstairs":1,"Downstairs":2,"ElevatorUp":3,"ElevatorDown":4}
ROUTES = {1:3,4:3,5:1,7:2,8:3,9:3,13:1,16:1,17:1,19:1}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def split(z):
    records = list(csv.DictReader(io.StringIO(z.read("AICOS-HAR/metadata.csv").decode("utf-8-sig"))))
    subjects = {r["AcquisitionID"].split("/")[0] for r in records}
    order = sorted(subjects,key=lambda s:hashlib.sha256((SEED+"|"+s).encode()).hexdigest())
    assert len(order)==106 and len(records)==5231
    groups = {s:("train" if i<64 else "validation" if i<85 else "final") for i,s in enumerate(order)}
    old = DISC.parent/"split-manifest.json"
    if old.exists():
        assert groups==json.loads(old.read_text(encoding="utf8"))["participant_to_split"]
    return groups


def census(z):
    grouping = split(z)
    members=set(z.namelist())
    all_events={}
    for n in sorted(members):
        if not n.endswith("/Accelerometer.txt"):
            continue
        _,s,activity,device,_=n.split("/")
        kind=activity.split("_")[0]
        label=CODES.get(kind,0)
        key=(grouping[s],s,activity,label)
        dev=n.rsplit("/",1)[0]
        info=(not bool(re.fullmatch(r"W[0-9]+",device.split("_")[0])),
              dev+"/Barometer.txt" in members,dev+"/Gyroscope.txt" in members,dev)
        all_events.setdefault(key,[]).append(info)
    return all_events


def inventory(events):
    summary={}
    for label in range(5):
        g={k:v for k,v in events.items() if k[-1]==label}
        summary[LABELS[label]]={
            "device_files":sum(len(v) for v in g.values()),"people":len(set(k[1] for k in g)),
            "subject_trials":len(g),"smartphone_trials":sum(int(max(v)[0]) for v in g.values()),
            "smartphone_devices":sum(sum(w[0] for w in v) for v in g.values())}
    return summary


def read_sensor(z, path, width):
    if path not in z.NameToInfo:
        return np.empty((0,width))
    raw=z.read(path).replace(b"\r",b"").strip().replace(b"\n",b",")
    a=np.fromstring(raw,sep=",").reshape(-1,width)
    a=a[np.isfinite(a).all(1)]
    a[:,0]*=1e-9
    if len(a)>1 and np.any(np.diff(a[:,0])<0):
        a=a[np.argsort(a[:,0])]
    return a


def features(acc,gyr,p):
    """Single feature vector for a whole acquisition. Time span is not a feature."""
    f=[]
    for sensor in [acc,gyr]:
        ok=len(sensor)>=8
        if not ok:
            f.extend([0.]*12)
            continue
        x=np.linalg.norm(sensor[:,1:4],axis=1)
        dt=np.maximum(1e-4,np.diff(sensor[:,0]))
        centered=x-np.median(x)
        q=np.quantile(x,[.05,.25,.5,.75,.95])
        jerk=np.abs(np.diff(x))/dt
        f.extend([1.,np.std(x),*q,np.mean(abs(centered)),*np.quantile(jerk,[.25,.5,.9]),
                  np.mean(np.abs(centered)>.5)])
    p=p[p[:,1]>0] if len(p) else p
    if len(p)>=8 and p[-1,0]-p[0,0]>1.:
        # Dimensionless pressure ratios work with both hPa and kPa.
        h=-8434.5*np.log(p[:,1]/np.median(p[:,1]))
        tau=p[:,0]-p[0,0]
        # Non-overlapping 1s bins for summary statistics only, not training examples.
        ix=np.floor(tau).astype(int)
        groups=np.split(h,np.where(np.diff(ix))[0]+1)
        profile=np.asarray([np.median(a) for a in groups])
        times=np.unique(ix)
        if len(profile)>=2:
            dh=profile[-1]-profile[0]
            rate=np.diff(profile)/np.diff(times)
            f.extend([1.,dh,abs(dh),np.ptp(profile),dh/max(tau[-1],1),
                      np.std(rate),*np.quantile(rate,[.05,.5,.95]),np.mean(rate>.1),
                      np.mean(rate<-.1),dh/(np.sum(np.abs(np.diff(profile)))+.01)])
    if len(f)==24:
        f.extend([0.]*12)
    return np.asarray(f)


def aicos(part):
    if part not in SPLITS:
        raise ValueError(part)
    output=CACHE/(part+".npz")
    with zipfile.ZipFile(ARCHIVE) as z:
        events=census(z)
        if part=="train":
            write(CACHE/"counts.json",inventory(events))
        rows=[]
        for (group,subject,activity,label),candidates in events.items():
            # Prefer a real phone, then pressure and gyro availability. Break ties by path.
            phone,_,_,path=max(candidates)
            if group!=part or not phone:
                continue
            a,g,p=(read_sensor(z,path+"/"+name+".txt",width) for name,width in
                   (("Accelerometer",4),("Gyroscope",4),("Barometer",2)))
            rows.append((features(a,g,p),label,subject,activity))
    x,y,subject,activity=map(np.asarray,zip(*rows))
    assert np.isfinite(x).all()
    np.savez_compressed(output,x=x,y=y,subject=subject,activity=activity)
    print(part,len(y),len(set(subject)),np.bincount(y),flush=True)


def advio():
    """Route-level facility tags plus previously fixed independent reference height intervals."""
    records = {r["name"]:r for r in json.loads(REFERENCE.read_text(encoding="utf8"))["records"]}
    out=[]
    for i, facility in ROUTES.items():
        name=f"advio-{i:02}"
        records_i = records[name]["references"]["primary"]["events"]
        folder=ADVIO/name/"iphone"
        sensors=[np.loadtxt(folder/f,delimiter=",") for f in ("accelerometer.csv","gyro.csv","barometer.csv")]
        for ev in records_i:
            if abs(ev["delta_h"])<2.0:
                continue
            start,end=ev["start"],ev["end"]
            y=2*facility-(ev["direction"]=="up")
            arrays=[d[(d[:,0]>=start)&(d[:,0]<=end)] for d in sensors]
            out.append((features(*arrays),y,i,start,end))
    x,y,session,start,end=map(np.asarray,zip(*out))
    np.savez_compressed(CACHE/"advio.npz",x=x,y=y,session=session,start=start,end=end)
    print("advio",len(y),np.bincount(y),flush=True)


if __name__=="__main__":
    if sha(ARCHIVE)!=OFFICIAL:
        raise ValueError("AICOS release differs")
    advio()
    aicos("train")
    aicos("validation")
