"""Aggregate development comparisons without publishing coordinates or paths."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent

def load(name):
    return json.loads((ROOT/name).read_text("utf8"))

def stamp(name):
    return hashlib.sha256((ROOT/name).read_text("utf8").encode()).hexdigest()

def compare(rows):
    def values(variant):
        scores = [v[variant] for v in rows.values()]
        t = {k:sum(r[k] for r in scores) for k in scores[0]}
        t["under95"] = sorted(st for st, v in rows.items()
                              if v[variant]["joint5"] * 100 < 95 * v[variant]["ticks"])
        t["menus95"] = t["trips"] - len(t["under95"])
        for k in ("joint3","joint5"):
            t[k+"Percent"] = round(100*t[k] / t["ticks"],4)
        return t

    def delta(key):
        return {st:v["after"][key]-v["base"][key] for st,v in sorted(rows.items())
                if v["after"][key] != v["base"][key]}

    diffs = {k:delta(k) for k in ("end","joint5","joint3","wrong","zone","blocked","unresolved","after5","turnRecovered","crosses")}
    return dict(base=values("base"),after=values("after"),deltas=diffs,
                gained=[k for k,v in diffs["end"].items() if v>0],
                lost=[k for k,v in diffs["end"].items() if v<0])

def build():
    output={}
    for part in ("fixed","independent"):
        table=load(part+".json")["stations"]
        cases={}
        for key in ("first","first_lag","second","second_lag","direct","turn"):
            casesets={k:entry[key] for k,entry in table.items() if key in entry}
            if casesets:
                cases[key]=compare(casesets)
        output[part]=cases
    return dict(digests={f:stamp(f) for f in ("fixed.json","independent.json","lock.json","audit.py")},cases=output)

if __name__=="__main__":
    result=build()
    if (ROOT/"audit.json").exists():
        assert load("audit.json")==result
    else:
        with (ROOT/"audit.json").open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    for stage,conditions in result["cases"].items():
        for k,s in conditions.items():
            a,b=s["base"],s["after"]
            print(stage,k,a["joint5Percent"],b["joint5Percent"],a["end"],b["end"],s["gained"],s["lost"])
