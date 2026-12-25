"""Opt-in download of the published archives. Keep private, do not extract."""
from urllib.request import urlopen, Request
from urllib.parse import quote
from pathlib import Path
from hashlib import md5
import os, shutil, time

ROOT=Path(os.environ["LOCALAPPDATA"])/"Jihagil"/"graphwalker-20374956"
URL="https://zenodo.org/api/records/20374956/files/"
FILES={
    'batch_FF_1.csv':(3268,'c27ef890ac07ebdbb2e8ea302154d73e'),
    'batch_FF_2.csv':(4853,'c34510d5d26fe5779bf9490f6c8837a2'),
    'batch_FF_3.csv':(3529,'8551fd993cfb50e4129f5dd6849bf49a'),
    'Floor Plans.zip':(1167030,'a9d7bd613adbb903174a693cde7a46d3'),
    'Ground Truths.zip':(63040,'227534d8aafdf13c52c62d8e89c9a04c'),
    'IMU.zip':(716363503,'a9371478c7e8d020a00b888873a21612')}

def verify(p):
    size,digest=FILES[p.name.removesuffix(".part")]
    if p.stat().st_size!=size:
        raise ValueError("incomplete source")
    h=md5(usedforsecurity=False)
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    if h.hexdigest()!=digest:
        raise ValueError("source differs from publisher manifest")

def fetch(key):
    ROOT.mkdir(parents=True,exist_ok=True)
    p=ROOT/key
    tmp=ROOT/(key+".part")
    size=FILES[key][0]
    if not p.exists():
        if shutil.disk_usage(ROOT).free<size*2:
            raise OSError("low disk")
        retries=0
        while (tmp.stat().st_size if tmp.exists() else 0)<size:
            offset=tmp.stat().st_size if tmp.exists() else 0
            req=Request(URL+quote(key)+"/content",headers={"Accept-Encoding":"identity"})
            if offset:
                req.add_header("Range","bytes="+str(offset)+"-")
            try:
                with urlopen(req,timeout=90) as res:
                    if res.status==206:
                        if not res.headers['Content-Range'].startswith(f"bytes {offset}-"):
                            raise ValueError("wrong byte range")
                    elif res.status!=200 or offset:
                        raise ValueError("expected resumable source")
                    with tmp.open("ab") as f:
                        while chunk:=res.read(1<<20):
                            if f.tell()+len(chunk)>size:
                                raise ValueError("longer than manifest")
                            f.write(chunk)
                if tmp.stat().st_size==offset:
                    raise OSError("empty response")
            except OSError:
                retries+=1
                if retries>3:
                    raise
                time.sleep(4*retries)
        verify(tmp)
        tmp.rename(p)
    else:
        verify(p)
    print("verified",key,size,flush=True)

if __name__=='__main__':
    for name in FILES:
        fetch(name)
