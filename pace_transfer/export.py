"""Build locally, round-trip the exact regressor and retain only aggregate parity."""
from hashlib import sha256
import json
from graph_walker.fetch import ROOT
from graph_walker.freeze import digest
from graph_walker.pace import prepare
from graph_walker.data import load_development
from stride_bridge.packing import encode
from stride_bridge.verify import compare,examples,synthetic
from pace_sources.wu import batches
from .check import HERE,manifest,store
from .model import fit,graph_rows,optical_rows,stack

NAME="stride-ffp1-wu-v1.bin"


def run():
    info=json.loads((HERE/"zone.json").read_text("utf8"))
    assert info["accept"] and info["source"]==manifest()
    model=fit((stack(graph_rows()),stack(optical_rows())))
    assert digest(model)==info["weights"]["joint"]
    raw=encode(model)
    target=ROOT/NAME
    if not target.exists():
        with target.open("xb") as f:
            f.write(raw)
    assert target.read_bytes()==raw
    result={"digest":sha256(raw).hexdigest(),"bytes":len(raw),"weights":digest(model),
            "source":{p:sha256((HERE/p).read_text("utf8").encode()).hexdigest() for p in
               ("zone.json","distance.json","export.py","../stride_bridge/live.mjs","../stride_bridge/replay.mjs",
                "../stride_bridge/packing.py","../stride_bridge/verify.py")}}
    result["graph"]=compare(target,[examples(model,prepare(o)) for _,o,_ in load_development()])
    for split in ("train","val"):
        cases=[examples(model,(b.t,b.x,None,b.imu_ok,None)) for b in batches(split)]
        result[split]=compare(target,cases)
    print(result["digest"],result["bytes"],[result[k]["ticks"] for k in ("graph","train","val")])
    store("portable.json",result)


if __name__=="__main__":
    run()
