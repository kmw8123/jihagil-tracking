"""IPIN Track 3. The scoring reader is used only after the model has been frozen."""
from __future__ import annotations
import hashlib, json, io, os, zipfile, urllib.request, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path(os.environ.get("JIHAGIL_DATA", ROOT/"local"))
YEAR = os.getenv("JIHAGIL_SITE", "2025")
TARGET = ROOT/"models"/("ipin"+YEAR)
SITE = LOCAL/YEAR
SOURCES = {
    "2025": ("17087349","120049c79f0e75bb8de5cb01ce50e299b7b0c29e5b75bad7d88655bd167f2d77"),
    "2022": ("7612915","9da6177ad77fd9cbc97c7cb499e94c7cd673251d3697ff02c189446a90def183"),
}
def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def dump(p,a):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(a,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8",newline="\n")

def archive():
    rec,expected=SOURCES[YEAR]
    path=Path(os.getenv("JIHAGIL_ARCHIVE",LOCAL/f"{YEAR}_IPIN_Competition_Track03.zip"))
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(".part")
        with urllib.request.urlopen(f"https://zenodo.org/records/{rec}/files/{path.name}?download=1",timeout=120) as r,tmp.open("wb") as f:
            shutil.copyfileobj(r,f)
        tmp.rename(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256" if len(expected)==64 else "md5").hexdigest()!=expected:
            raise ValueError("Archive integrity check failed")
    return zipfile.ZipFile(path)

def parse(blob):
    rows={name:[] for name in ("ACCE","GYRO","PRES","GNSS","POSI")}
    for raw in blob.splitlines():
        if raw[:4] not in (b"ACCE",b"GYRO",b"PRES",b"GNSS",b"POSI"):continue
        v=raw.split(b";"); key=v[0].decode("ascii")
        if key not in rows: continue
        try:
            cols={"GNSS":(1,3,4,7),"POSI":(1,3,4,5),"PRES":(1,3)}.get(key,(1,3,4,5))
            row=[float(v[k]) for k in cols]
        except (ValueError,IndexError):continue
        rows[key].append(row)
    for key,seq in rows.items():
        q=np.array(seq,float).reshape(-1,2 if key=="PRES" else 4)
        q=q[np.isfinite(q).all(axis=1)]
        if key=="PRES":q=q[q[:,1]>0]
        if key=="GNSS":q=q[(q[:,3]>0)&(np.abs(q[:,1])<=90)&(np.abs(q[:,2])<=180)]
        rows[key]=q[np.argsort(q[:,0],kind="stable")]
    return rows

def split_members(names):
    names=sorted(n for n in names if n.lower().endswith(".txt"))
    if YEAR=="2025":
        return {k:[n for n in names if token in n] for k,token in (("train","/01 - Training/"),("validation","/02 - Testing/"),("test","/03 - Scoring/"))}
    if YEAR=="2022":
        return {k:[n for n in names if token in n] for k,token in (("train","(training)/"),("validation","(validation)/"),("test","(final test)/"))}
    raise ValueError(YEAR)

def scoring_refs(archive,n):
    path=next(s for s in archive.namelist() if s.endswith("/GT_"+Path(n).stem.replace("sorted","")+".csv"))
    text=archive.read(path).decode('utf-8-sig').strip()
    q=np.loadtxt(io.StringIO(text),delimiter="," if "," in text.splitlines()[0] else None)
    # Official scoring columns are time, longitude, latitude, floor.
    return q[:,[0,2,1,3]]

def read_local(part):
    for item in sorted((SITE/part).glob("*.npz")):
        with np.load(item,allow_pickle=False) as data:
            yield item.stem,dict(data)

def prepare():
    records={}
    with archive() as z:
        parts=split_members(z.namelist())
        assert all(parts.values())
        assert len(set(sum(parts.values(),[])))==sum(map(len,parts.values()))
        for k,names in parts.items():
            records[k]=[]
            for i,n in enumerate(names):
                rec=dict(id=f"{k}-{i:03}",source_id=hashlib.sha256(n.encode()).hexdigest())
                records[k].append(rec)
                if k=="test":continue
                src=z.read(n)
                raw=parse(src)
                rec["sha256"]=hashlib.sha256(src).hexdigest()
                rec["samples"]={t:len(a) for t,a in raw.items()}
                out=SITE/k/(rec["id"]+".npz")
                out.parent.mkdir(exist_ok=True,parents=True)
                np.savez(out,**raw)
                if i%12==0:print(k,i,rec["samples"],flush=True)
    dump(TARGET/"splits.json",dict(year=YEAR,source="https://doi.org/10.5281/zenodo."+SOURCES[YEAR][0],splits=records))
    print("Split by official recording groups", {k:len(v) for k,v in records.items()})

if __name__=="__main__":prepare()
