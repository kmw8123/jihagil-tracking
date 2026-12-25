"""Generate a compact paired audit. No coordinates or keys from a sensor stream."""
from pathlib import Path
from hashlib import sha256
import json

HERE=Path(__file__).resolve().parent
CONDITIONS=["first","second","first_lag","second_lag","direct","turn"]
SCORES=["trips","ticks","joint3","joint5","passBoth","zone","wrong","far","both","pending",
        "missing","blocked","unresolved","level_pending","end","recovered","diverged","within10s",
        "turns","after","after3","after5","afterMissing","afterWrong","afterZone","turnRecovered","turnDelay"]


def read(f):
    return json.loads((HERE/f).read_text(encoding="utf8"))


def fingerprint(f):
    return sha256((HERE/f).read_text(encoding="utf8").encode()).hexdigest()


def paired(name):
    if name in ("turn","direct"):
        data=read("challenge.json")["stations"]
        return {k:(v[name+"_safe"],v[name+"_forecast"]) for k,v in data.items() if name+"_safe" in v}
    batch=name.split("_")[0]+".json"
    prefix="lag_" if name.endswith("_lag") else ""
    a=read(batch)["stations"]
    b=read("forecast-"+batch)["stations"]
    assert set(a)==set(b)
    return {k:(a[k][prefix+"safe"],v[prefix+"forecast"]) for k,v in b.items()}


def report(rows):
    ids=sorted(rows)
    for old,new in rows.values():
        for k in ("ticks","missing","after","afterMissing","turns"):
            assert old.get(k)==new.get(k)
    def tally(j):
        v=[rows[k][j] for k in ids]
        points={key:sum(r[key] for r in v) for key in SCORES if key in v[0]}
        for key in ("joint3","joint5"):
            points[key+"Pct"]=round(points[key]*100/points["ticks"],4)
        points["menus95"]=sum(100*r["joint5"]>=95*r["ticks"] for r in v)
        points["under95"]=[k for k in ids if rows[k][j]["joint5"]*100<rows[k][j]["ticks"]*95]
        return points
    def diff(k,metric):
        return rows[k][1][metric]-rows[k][0][metric]
    return dict(baseline=tally(0),candidate=tally(1),
                gained=[k for k in ids if diff(k,"end")==1],
                lost=[k for k in ids if diff(k,"end")==-1],
                improved=sum(diff(k,"joint5")>0 for k in ids),
                regressed={k:diff(k,"joint5") for k in ids if diff(k,"joint5")<0},
                worseZone={k:diff(k,"zone") for k in ids if diff(k,"zone")>0},
                worseFloor={k:diff(k,"wrong") for k in ids if diff(k,"wrong")>0})


def build():
    files=["first.json","second.json","forecast-first.json","forecast-second.json",
           "lock.json","challenge.json","compare.py"]
    return {"source":{f:fingerprint(f) for f in files},
            "cases":{key:report(paired(key)) for key in CONDITIONS}}


if __name__=="__main__":
    out=build()
    f=HERE/"audit.json"
    if not f.exists():
        with f.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
    else:
        assert read(f)==out
    for k,q in out["cases"].items():
        p,r=q["baseline"],q["candidate"]
        print(k, p["joint5Pct"],r["joint5Pct"],"end",p["end"],r["end"],
              "won",len(q["gained"]),"lost",len(q["lost"]),"lower",len(q["regressed"]))
