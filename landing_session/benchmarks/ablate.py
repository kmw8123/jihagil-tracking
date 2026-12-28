"""One pass, identical inertial input, no training or test archive."""
from . import as4 as a
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import numpy as np

# Fast path for the SHA-256-pinned NIST archive. Do not read the auxiliary
# checkpoint field. Reject a different wire format rather than skipping frames.
V = rb"[\x80-\xff]*[\x00-\x7f]"
PREFIX = re.compile(rb"(?:\x08"+V+rb")?\x10("+V+rb")(?:\x18"+V+
                    rb")?\x22("+V+rb")\x08("+V+rb")")
CHANNEL = struct.Struct("<fff")
def var(buf):
    return sum((x&127)<<(7*i) for i,x in enumerate(buf))

def select(raw,origin):
    pos = 0
    data = bytearray()
    count = {1:0,4:0,9:0}
    while pos<len(raw):
        n = raw[pos]
        pos += 1
        if n>=128:
            start = pos-1
            while raw[pos]&128:
                pos += 1
            pos += 1
            n = var(raw[start:pos])
        end = pos+n
        m = PREFIX.match(raw,pos,end)
        a.require(m and end<=len(raw), "Unexpected NIST wire format")
        channel = m[3]
        if channel in (b"\x01",b"\x04",b"\x09"):
            ms = var(m[1])-origin
            if ms>=0:
                ch = channel[0]
                a.require(raw[end-16:end-12]==b"\x22\x0e\x0a\x0c",
                          "Unexpected packed vector")
                data.extend(a.PACK.pack(ms,ch,*CHANNEL.unpack_from(raw,end-12)))
                count[ch]+=1
        pos=end
    return data,dict(zip(("accel","gyro","gravity"),count.values()))

def pair(x):
    return dict(median_m=round(float(np.median(x)),5),sum_m=round(float(x.sum()),5))

def evaluate(z,entry,weights,ref):
    name=entry.filename.replace("_Sensors_", "_Dots_")
    with z.open(name) as f:
        launch=next(a.dot_reader(f))[1]
    rows,count=select(z.read(entry),launch)
    a.require(count==ref["samples"],"Input counts differ")
    result=subprocess.run(["node","--single-threaded",str(a.HERE/"ablate.mjs"),str(weights)],
                          input=rows,stdout=subprocess.PIPE,check=True)
    replay=json.loads(result.stdout)
    base=a.score(z,name,launch,replay["full"])
    a.require(all(base[k]==ref[k] for k in base),"Reproduction of baseline failed")
    with z.open(name) as f:
        times=np.array(list(a.dot_reader(f)),np.int64)[:,1]-launch
    table=list(a.csv.reader(a.StringIO(z.read(a.INDEX).decode("utf-8-sig"))))[1:]
    xyz=np.array([r[-3:] for r in table],float)
    flights=[r for r in a.groups(xyz) if r[2]!="landing"]
    lengths={}
    for k,v in replay.items():
        rows=a.intervals(xyz,times,v,flights)
        a.require(len(rows)==48 and sum(r["missing"] for r in rows)==0,"Coverage mismatch")
        lengths[k]=np.array([r["distance"] for r in rows])
    gt=np.array([r["horizontal"] for r in rows])
    delta={name: lengths[b]-lengths[c] for name,b,c in [
        ("stop","stop","raw"),("upper","capped","stop"),("lower","bounded","capped"),
        ("smooth","full","bounded")]}
    np.testing.assert_allclose(lengths["raw"]-gt+sum(delta.values()),lengths["full"]-gt,
                               rtol=0,atol=1e-9)
    compare={k:pair(lengths["full"]-lengths[v]) for k,v in [
             ("lower","noFloor"),("smooth","bounded"),("stop","noStop"),("upper","noCap")]}
    return dict(flights=48,missing_ticks=0,baseline_reproduced=True,
                reference=pair(gt),length={k:pair(v) for k,v in lengths.items()},
                signed_error={k:pair(v-gt) for k,v in lengths.items()},
                sequential_change={k:pair(v) for k,v in delta.items()},
                full_minus_disabled=compare)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pace",type=Path)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    source=json.loads((a.HERE/"summary.json").read_text("utf8"))
    a.require(hashlib.sha256(args.pace.read_bytes()).hexdigest()==source["weights_sha256"],
              "Model mismatch")
    a.require(all(a.digest(a.ROOT/p)==d for p,d in source["source_sha256_lf"].items()),
              "Baseline source mismatch")
    out={k:source[k] for k in ("source","people","walks","field_verified","independent_test",
                               "archive_sha256","weights_sha256")}
    out["source_sha256_lf"]={k:a.digest(a.HERE/k) for k in ("ablate.py","ablate.mjs")}
    out["devices"]={}
    with a.reference.archive(offline=True) as z:
        for (task,model),entry in sorted(a.index(z).items()):
            if task!="AS4":
                continue
            d=evaluate(z,entry,args.pace,source["devices"][model])
            out["devices"][model]=d
            print(model,d["signed_error"]["raw"],d["sequential_change"],
                  d["signed_error"]["full"],d["full_minus_disabled"],flush=True)
    a.require(len(out["devices"])==4,"Expected four devices")
    p=a.HERE/"ablate.json"
    if args.save:
        a.require(not p.is_symlink(),"Unexpected output link")
        p.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n","utf8")
    else:
        a.require(json.loads(p.read_text("utf8"))==out,"Aggregate differs")

if __name__=="__main__":
    main()
