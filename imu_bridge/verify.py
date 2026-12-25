"""Pipe development observations only through a local, non-networked node process."""
import subprocess
import json
from pathlib import Path
from hashlib import sha256
from graph_walker.data import load_development
from graph_walker.pace import prepare
from graph_walker.dev import previous

HERE=Path(__file__).resolve().parent


def stream_inputs(obs):
    t,x,h,ok,_=prepare(obs)
    bins={}
    for key,name in [("TotalAcceleration","accel"),("Gyroscope","gyro"),("Gravity","gravity")]:
        a=obs.sensors[key]
        right=previous(a[:,0],t)+1
        bins[name]=[a[i:j] for i,j in zip([0,*right[:-1]],right)]
    yield {"start":obs.heading}
    for i,sec in enumerate(t):
        sensors={k:b[i].tolist() for k,b in bins.items()}
        yield {"obs":dict(seconds=sec,**sensors),"x":x[i].tolist(),
               "ok":bool(ok[i]),"heading":float(h[i]) if ok[i] else None}


def main():
    with subprocess.Popen(["node",str(HERE/"compare.mjs")],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True,encoding="utf8") as p:
        for _,obs,_ in load_development():
            for row in stream_inputs(obs):
                p.stdin.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        p.stdin.close()
        raw=p.stdout.read()
        if p.wait():
            raise ValueError("sensor bridge failed")
    data=json.loads(raw)
    print(data)
    if data["walks"]!=42 or data["ticks"]!=10757 or data["featureDiff"] or data["err"]>1e-8:
        raise AssertionError("mismatch")
    data["source"]={name:sha256((HERE/name).read_text(encoding="utf8").encode()).hexdigest()
                    for name in ["input.mjs","compare.mjs","verify.py"]}
    data["worst"]=[float(f"{v:.3g}") for v in data["worst"]]
    data["err"]=float(f"{data['err']:.3g}")
    target=HERE/"results.json"
    if target.exists():
        old=json.loads(target.read_text(encoding="utf8"))
        for k in ("walks","ticks","valid","featureDiff","source"):
            assert old[k]==data[k]
    else:
        with target.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,indent=2)
            f.write("\n")


if __name__=="__main__":
    main()
